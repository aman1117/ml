#pragma once
/// @file
/// The calculator behind the tool of the same name: read the text into a tree, then compute the tree and
/// refuse every node that is not plain arithmetic.
///
/// Why not hand the text to something that can already compute, such as a shell or a script interpreter?
/// Because it can do everything else too. The text comes from a model, and the model may just have read a
/// document written by an attacker. Here there is nothing to break out of: the parser knows eight kinds
/// of nodes, and evaluate() computes five of them with a short list of functions.
///
/// Grammar, the later the line the tighter it binds:
///
///     list    := sum { "," sum }                      always an error, but one worth explaining
///     sum     := product { (+ | -) product }
///     product := signed { (* | / | // | %) signed }
///     signed  := (+ | -) signed | power
///     power   := item [ ** signed ]                   from right to left: 2**3**2 = 2**9
///     item    := (number | name | "text" | "(" list ")") { "(" list ")" | .name }

#include <cmath>
#include <functional>
#include <map>
#include <numbers>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "common/fmt.hpp"
#include "common/text.hpp"

namespace agents {

using namespace lab;

/// What went wrong, in words the model can act on.
struct CalculatorError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/// Whole numbers stay whole (17 * 23 is 391, not 391.0) as long as they fit in 64 bits.
using Number = std::variant<i64, double>;

inline bool is_whole(const Number& x) { return std::holds_alternative<i64>(x); }
inline double as_real(const Number& x) {
    return is_whole(x) ? static_cast<double>(std::get<i64>(x)) : std::get<double>(x);
}

// ---------------------------------------------------------------- text -> tree

struct Node {
    enum Kind { Constant, Name, Text, Sign, Operation, Call, Attribute, Tuple } kind;
    std::string text;         ///< the operator or the name
    Number value = i64{0};    ///< of a Constant
    std::vector<Node> parts;  ///< operands; for a Call: the function, then its arguments

    std::string kind_name() const {
        static constexpr const char* names[] = {"Constant", "Name", "Text", "Sign", "Operation", "Call", "Attribute",
                                                "Tuple"};
        return names[kind];
    }
};

/// Turns text into a Node, or throws std::invalid_argument if it is not an expression.
class ExpressionParser {
  public:
    explicit ExpressionParser(std::string_view text) : text_(text) {}
    Node parse() {
        Node n = list();
        if (peek() != '\0') fail();
        return n;
    }

  private:
    [[noreturn]] static void fail() { throw std::invalid_argument("not an expression"); }
    char peek() {
        while (at_ < text_.size() && std::isspace(static_cast<unsigned char>(text_[at_]))) ++at_;
        return at_ < text_.size() ? text_[at_] : '\0';
    }
    bool take(std::string_view s) {
        peek();
        if (text_.substr(at_, s.size()) != s) return false;
        at_ += s.size();
        return true;
    }

    Node list() {
        if (++depth_ > 100) fail();  // text from outside must not decide how deep we recurse
        Node first = sum();
        if (peek() == ',') {
            first = {Node::Tuple, "", {}, {std::move(first)}};
            while (take(",") && peek() != ')' && peek() != '\0') first.parts.push_back(sum());
        }
        --depth_;
        return first;
    }
    Node sum() {
        Node left = product();
        for (;;) {
            if (take("+")) left = {Node::Operation, "+", {}, {std::move(left), product()}};
            else if (take("-")) left = {Node::Operation, "-", {}, {std::move(left), product()}};
            else return left;
        }
    }
    Node product() {
        Node left = sign();
        for (;;) {
            std::string op;
            for (const char* o : {"//", "/", "%", "*"})
                if (op.empty() && take(o)) op = o;
            if (op.empty()) return left;
            left = {Node::Operation, op, {}, {std::move(left), sign()}};
        }
    }
    Node sign() {
        for (const char* s : {"-", "+"})
            if (take(s)) {
                if (++depth_ > 100) fail();
                Node n{Node::Sign, s, {}, {sign()}};
                --depth_;
                return n;
            }
        return power();
    }
    Node power() {
        Node base = item();
        if (!take("**")) return base;
        return {Node::Operation, "**", {}, {std::move(base), sign()}};
    }
    Node item() {
        Node n = atom();
        for (;;) {
            if (take("(")) {
                n = {Node::Call, "", {}, {std::move(n)}};
                if (take(")")) continue;
                Node args = list();
                if (args.kind == Node::Tuple) n.parts.insert(n.parts.end(), args.parts.begin(), args.parts.end());
                else n.parts.push_back(std::move(args));
                if (!take(")")) fail();
            } else if (peek() == '.') {
                ++at_;
                n = {Node::Attribute, name(), {}, {std::move(n)}};
            } else {
                return n;
            }
        }
    }
    Node atom() {
        const char c = peek();
        if (take("(")) {
            Node inside = list();
            if (!take(")")) fail();
            return inside;
        }
        if (c == '\'' || c == '"') {
            const std::size_t end = text_.find(c, at_ + 1);
            if (end == std::string_view::npos) fail();
            Node n{Node::Text, std::string(text_.substr(at_ + 1, end - at_ - 1)), {}, {}};
            at_ = end + 1;
            return n;
        }
        if (is_digit(c) || c == '.') return {Node::Constant, "", number(), {}};
        return {Node::Name, name(), {}, {}};
    }
    static bool is_digit(char c) { return c >= '0' && c <= '9'; }
    static bool is_letter(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; }
    std::string name() {
        const std::size_t begin = at_;
        while (at_ < text_.size() && (is_letter(text_[at_]) || (at_ > begin && is_digit(text_[at_])))) ++at_;
        if (at_ == begin) fail();
        return std::string(text_.substr(begin, at_ - begin));
    }
    /// 12  1.5  .5  1e-3
    Number number() {
        const std::size_t begin = at_;
        const auto digits = [&] {
            const std::size_t from = at_;
            while (at_ < text_.size() && is_digit(text_[at_])) ++at_;
            return at_ - from;
        };
        std::size_t n = digits();
        bool whole = true;
        if (at_ < text_.size() && text_[at_] == '.') whole = false, ++at_, n += digits();
        if (n == 0) fail();
        if (at_ < text_.size() && (text_[at_] == 'e' || text_[at_] == 'E')) {
            whole = false, ++at_;
            if (at_ < text_.size() && (text_[at_] == '+' || text_[at_] == '-')) ++at_;
            if (digits() == 0) fail();
        }
        if (at_ < text_.size() && is_letter(text_[at_])) fail();  // 5km
        const std::string s(text_.substr(begin, at_ - begin));
        if (whole && n <= 18) return static_cast<i64>(std::stoll(s));
        return std::strtod(s.c_str(), nullptr);
    }

    std::string_view text_;
    std::size_t at_ = 0;
    int depth_ = 0;
};

// ---------------------------------------------------------------- tree -> number

/// A real result, or an error: infinity and "not a number" would only confuse the next step.
inline Number checked(double x) {
    if (std::isnan(x)) throw CalculatorError("math domain error");
    if (std::isinf(x)) throw CalculatorError("the result is too large");
    return x;
}

inline Number operate(const std::string& op, const Number& a, const Number& b) {
    const double x = as_real(a), y = as_real(b);
    // 9**9**9 has 369,693,100 digits. A calculator with exact whole numbers would hang on these seven
    // characters: a classic attack on "safe" calculators.
    if (op == "**" && (std::fabs(y) > 64 || std::fabs(x) > 1e6))
        throw CalculatorError("exponent too large (|base| <= 1e6, |exponent| <= 64)");
    if ((y == 0 && (op == "/" || op == "//" || op == "%")) || (op == "**" && x == 0 && y < 0))
        throw CalculatorError("division by zero");
    if (op == "/") return checked(x / y);
    const double r = op == "+"    ? x + y
                     : op == "-"  ? x - y
                     : op == "*"  ? x * y
                     : op == "**" ? std::pow(x, y)
                     : op == "%"  ? floormod(x, y)
                                  : std::round((x - floormod(x, y)) / y);
    if (!is_whole(a) || !is_whole(b) || (op == "**" && y < 0) || std::fabs(r) > 9e18) return checked(r);

    const i64 n = std::get<i64>(a), m = std::get<i64>(b);  // the exact result fits
    if (op == "+") return n + m;
    if (op == "-") return n - m;
    if (op == "*") return n * m;
    if (op == "%") return floormod(n, m);
    if (op == "//") return floordiv(n, m);
    i64 product = 1;
    for (i64 k = 0; k < m; ++k) product *= n;
    return product;
}

struct Function {
    std::size_t least, most;  ///< how many numbers it takes
    std::function<Number(const std::vector<Number>&)> apply;
};
inline const std::map<std::string, Function>& allowed_functions() {
    using Args = std::vector<Number>;
    const auto real = [](double (*fn)(double)) {
        return Function{1, 1, [fn](const Args& a) { return checked(fn(as_real(a[0]))); }};
    };
    const auto whole = [](double (*fn)(double)) {
        return Function{
            1, 1, [fn](const Args& a) {
                const double r = fn(as_real(a[0]));
                return is_whole(a[0]) ? a[0] : std::fabs(r) < 9e18 ? Number(static_cast<i64>(r)) : Number(r);
            }};
    };
    const auto pick = [](bool largest) {
        return Function{2, 99, [largest](const Args& a) {
                            Number best = a[0];
                            for (const Number& x : a)
                                if (largest ? as_real(x) > as_real(best) : as_real(x) < as_real(best)) best = x;
                            return best;
                        }};
    };
    static const std::map<std::string, Function> all = {
        {"sqrt", real([](double x) { return std::sqrt(x); })},
        {"exp", real([](double x) { return std::exp(x); })},
        {"sin", real([](double x) { return std::sin(x); })},
        {"cos", real([](double x) { return std::cos(x); })},
        {"log2", real([](double x) { return x > 0 ? std::log2(x) : NAN; })},
        {"log10", real([](double x) { return x > 0 ? std::log10(x) : NAN; })},
        {"log",
         {1, 2,
          [](const Args& a) {  // log(x) is the natural logarithm, log(x, b) has base b
              const auto ln = [](const Number& x) { return as_real(x) > 0 ? std::log(as_real(x)) : NAN; };
              return checked(a.size() == 1 ? ln(a[0]) : ln(a[0]) / ln(a[1]));
          }}},
        {"abs",
         {1, 1,
          [](const Args& a) {
              return is_whole(a[0]) ? Number(std::abs(std::get<i64>(a[0]))) : Number(std::fabs(as_real(a[0])));
          }}},
        {"round",
         {1, 2,
          [whole](const Args& a) {
              if (a.size() == 1)
                  return whole([](double x) { return std::nearbyint(x); }).apply(a);  // 2.5 -> 2, 3.5 -> 4
              return is_whole(a[0]) ? a[0] : checked(round_to(as_real(a[0]), static_cast<int>(as_real(a[1]))));
          }}},
        {"floor", whole([](double x) { return std::floor(x); })},
        {"ceil", whole([](double x) { return std::ceil(x); })},
        {"min", pick(false)},
        {"max", pick(true)}};
    return all;
}

/// Compute a tree. Anything that is not on the list is refused, whatever it is.
inline Number evaluate(const Node& n) {
    const auto& functions = allowed_functions();
    switch (n.kind) {
        case Node::Constant:
            return is_whole(n.value) ? n.value : checked(as_real(n.value));
        case Node::Sign:
            return n.text == "+" ? evaluate(n.parts[0]) : operate("-", i64{0}, evaluate(n.parts[0]));
        case Node::Operation:
            return operate(n.text, evaluate(n.parts[0]), evaluate(n.parts[1]));
        case Node::Name:
            if (n.text == "pi") return std::numbers::pi;
            if (n.text == "e") return std::numbers::e;
            break;
        case Node::Call: {
            const auto fn = n.parts[0].kind == Node::Name ? functions.find(n.parts[0].text) : functions.end();
            if (fn == functions.end()) break;
            std::vector<Number> args;
            for (std::size_t i = 1; i < n.parts.size(); ++i) args.push_back(evaluate(n.parts[i]));
            const auto& [least, most, apply] = fn->second;
            if (args.size() < least || args.size() > most)
                throw CalculatorError(f("{}(): takes {} number(s), got {}", fn->first, least, args.size()));
            try {
                return apply(args);
            } catch (const CalculatorError& e) {
                throw CalculatorError(fn->first + "(): " + e.what());
            }
        }
        case Node::Tuple:
            if (std::all_of(n.parts.begin(), n.parts.end(), [](const Node& p) { return p.kind == Node::Constant; }))
                throw CalculatorError("a ',' inside a number? Write 107776, not 107,776.");
            break;
        default:
            break;
    }
    std::vector<std::string> names;
    for (const auto& [name, fn] : functions) names.push_back(name);
    throw CalculatorError(
        f("unsupported syntax '{}'. Allowed: numbers, + - * / // % ** ( ), {}, pi, e.", n.kind_name(), names));
}

inline Number calculate(const std::string& expression) {
    const std::string text = replace_all(replace_all(replace_all(expression, "^", "**"), "×", "*"), "÷", "/");
    Node tree{Node::Constant, "", {}, {}};
    try {
        tree = ExpressionParser(text).parse();
    } catch (const std::invalid_argument&) {
        throw CalculatorError("could not parse " + repr(expression) +
                              " as arithmetic. Use only numbers and + - * / ** ( ), e.g. '(3 + 4) * 2'.");
    }
    return evaluate(tree);
}

}  // namespace agents
