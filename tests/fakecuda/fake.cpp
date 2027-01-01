// A stand-in for libcuda.so.1 that runs PTX on the CPU: only the calls and
// instructions minigrad uses. Anything unknown aborts. For testing only.
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>
using namespace std;
typedef uint64_t u64;
typedef int64_t s64;
typedef uint32_t u32;
typedef int32_t s32;
#define DIE(...)                               \
  do {                                         \
    fprintf(stderr, "fakecuda: " __VA_ARGS__); \
    fprintf(stderr, "\n");                     \
    abort();                                   \
  } while (0)

enum Ty { U8, S8, U16, S16, F16, U32, S32, U64, S64, F32, F64, PRED, NONE };
static int bytes(Ty t) {
  switch (t) {
    case U8:
    case S8:
      return 1;
    case U16:
    case S16:
    case F16:
      return 2;
    case U32:
    case S32:
    case F32:
      return 4;
    case U64:
    case S64:
    case F64:
      return 8;
    default:
      return 0;
  }
}
static Ty ty(const string& s) {
  static const map<string, Ty> m = {
      {"u8", U8},   {"b8", U8},   {"s8", S8},   {"u16", U16},
      {"b16", U16}, {"s16", S16}, {"f16", F16}, {"u32", U32},
      {"b32", U32}, {"s32", S32}, {"u64", U64}, {"b64", U64},
      {"s64", S64}, {"f32", F32}, {"f64", F64}, {"pred", PRED}};
  auto i = m.find(s);
  return i == m.end() ? NONE : i->second;
}

enum Op {
  MOV,
  LDG,
  LDS,
  LDP,
  STG,
  STS,
  ADD,
  SUB,
  MUL,
  MULW,
  MAD,
  FMA,
  DIV,
  REM,
  MIN_,
  MAX_,
  NEG,
  ABS_,
  SQRT_,
  SHL,
  SHR,
  AND,
  OR,
  XOR,
  CVT,
  SETP,
  SELP,
  BRA,
  BAR,
  RET,
  RED,
  CAS,
  MMA,
  LDM,
  PACK,
  TF
};
enum Cmp { LT, LE, GT, GE, EQ, NE, NEU, NAN_ };
enum Round { RN, RZI, RNI };
struct Operand {
  bool reg = false;
  u64 v = 0;
};
struct Ins {
  Op op;
  Ty t = NONE, from = NONE;
  int guard = -1;
  bool guard_not = false;
  int d = -1, d2 = -1;
  Operand a, b, c;
  s64 off = 0;
  int target = -1;
  Cmp cmp = LT;
  Round round = RN;
  int vec = 1;
  int vregs[4];
  int ma[4], mb[2], mc[4];
  string text;
};
struct Entry {
  string name;
  vector<string> params;
  vector<Ins> code;
  int nregs = 0;
  int shared = 0;
};
enum { TID = 0, CTAID = 1, NTID = 2, NCTAID = 3, FIRST = 4 };

static string trim(string s) {
  size_t a = s.find_first_not_of(" \t\n\r");
  if (a == string::npos) return "";
  size_t b = s.find_last_not_of(" \t\n\r");
  return s.substr(a, b - a + 1);
}
static vector<string> split(const string& s, char c) {
  vector<string> o;
  string cur;
  int depth = 0;
  for (char x : s) {
    if (x == '{' || x == '[') depth++;
    if (x == '}' || x == ']') depth--;
    if (x == c && !depth) {
      o.push_back(trim(cur));
      cur = "";
    } else
      cur += x;
  }
  if (trim(cur) != "") o.push_back(trim(cur));
  return o;
}

struct Parser {
  Entry e;
  map<string, int> regs;
  map<string, int> labels;
  map<string, int> shared;
  vector<pair<int, string>> fix;
  int reg(const string& n) {
    if (n == "%tid.x") return TID;
    if (n == "%ctaid.x") return CTAID;
    if (n == "%ntid.x") return NTID;
    if (n == "%nctaid.x") return NCTAID;
    auto i = regs.find(n);
    if (i != regs.end()) return i->second;
    int r = FIRST + regs.size();
    regs[n] = r;
    return r;
  }
  Operand operand(const string& s, Ty t) {
    Operand o;
    if (s[0] == '%') {
      o.reg = true;
      o.v = reg(s);
      return o;
    }
    if (shared.count(s)) {
      o.v = shared[s];
      return o;
    }
    if (s.compare(0, 2, "0f") == 0) {
      o.v = strtoull(s.c_str() + 2, 0, 16);
      if (t != F32) DIE("0f literal in %d: %s", t, s.c_str());
      return o;
    }
    if (s.compare(0, 2, "0d") == 0) {
      o.v = strtoull(s.c_str() + 2, 0, 16);
      if (t != F64) DIE("0d literal: %s", s.c_str());
      return o;
    }
    if (t == F32 || t == F64) DIE("integer literal for a float: %s", s.c_str());
    char* end;
    bool neg = s[0] == '-';
    u64 v = strtoull(s.c_str() + neg, &end, 0);
    if (*end) DIE("operand '%s'", s.c_str());
    o.v = neg ? (u64)(-(s64)v) : v;
    if (bytes(t) == 4) o.v = (u32)o.v;
    return o;
  }
  void address(Ins& i, string s) {
    if (s[0] != '[') DIE("address %s", s.c_str());
    s = s.substr(1, s.size() - 2);
    size_t p = s.find('+');
    if (p != string::npos) {
      i.off = atoll(s.c_str() + p + 1);
      s = trim(s.substr(0, p));
    }
    if (s[0] == '%') {
      i.a.reg = true;
      i.a.v = reg(s);
    } else
      DIE("address %s", s.c_str());
  }
  void statement(string s) {
    s = trim(s);
    if (s.empty()) return;
    Ins i;
    i.text = s;
    if (s[0] == '@') {
      size_t p = s.find_first_of(" \t\n");
      string g = s.substr(1, p - 1);
      if (g[0] == '!') {
        i.guard_not = true;
        g = g.substr(1);
      }
      if (!regs.count(g)) DIE("guard %s never set", g.c_str());
      i.guard = reg(g);
      s = trim(s.substr(p));
    }
    if (s.compare(0, 4, ".reg") == 0) return;
    if (s.compare(0, 7, ".shared") == 0) {
      size_t b = s.find('['), n = s.rfind(' ', b);
      string name = trim(s.substr(n, b - n));
      e.shared = (e.shared + 15) & ~15;
      shared[name] = e.shared;
      e.shared += atoi(s.c_str() + b + 1);
      return;
    }
    size_t p = s.find_first_of(" \t\n");
    string mn = s.substr(0, p);
    string rest = p == string::npos ? "" : trim(s.substr(p));
    vector<string> m = split(mn, '.'), o = split(rest, ',');
    auto has = [&](const char* x) {
      return find(m.begin(), m.end(), x) != m.end();
    };
    const string& h = m[0];
    Ty t = ty(m.back());
    i.t = t;
    auto need = [&](size_t n) {
      if (o.size() != n) DIE("%zu operands wanted: %s", n, i.text.c_str());
    };
    auto type = [&]() {
      if (t == NONE) DIE("type of %s", i.text.c_str());
    };
    if (h == "ret") {
      i.op = RET;
    } else if (h == "bra") {
      i.op = BRA;
      need(1);
      fix.push_back({(int)e.code.size(), o[0]});
    } else if (h == "bar") {
      i.op = BAR;
    } else if (h == "ld") {
      type();
      need(2);
      if (has("param")) {
        i.op = LDP;
        string n = o[1].substr(1, o[1].size() - 2);
        auto q = find(e.params.begin(), e.params.end(), n);
        if (q == e.params.end()) DIE("no parameter %s", n.c_str());
        i.a.v = q - e.params.begin();
      } else {
        i.op = has("global") ? LDG : LDS;
        address(i, o[1]);
      }
      if (has("v4")) {
        i.vec = 4;
        auto v = split(o[0].substr(1, o[0].size() - 2), ',');
        for (int k = 0; k < 4; k++) i.vregs[k] = reg(v[k]);
      } else
        i.vregs[0] = reg(o[0]);
    } else if (h == "st") {
      type();
      need(2);
      i.op = has("global") ? STG : STS;
      address(i, o[0]);
      if (has("v2") || has("v4")) {
        i.vec = has("v2") ? 2 : 4;
        auto v = split(o[1].substr(1, o[1].size() - 2), ',');
        if ((int)v.size() != i.vec) DIE("%s", i.text.c_str());
        for (int k = 0; k < i.vec; k++) i.vregs[k] = reg(v[k]);
      } else
        i.b = operand(o[1], t);
    } else if (h == "ldmatrix") {
      need(2);
      i.op = LDM;
      i.vec = has("trans");
      if (mn != "ldmatrix.sync.aligned.m8n8.x4.shared.b16" &&
          mn != "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16")
        DIE("%s", i.text.c_str());
      auto v = split(o[0].substr(1, o[0].size() - 2), ',');
      if (v.size() != 4) DIE("%s", i.text.c_str());
      for (int k = 0; k < 4; k++) i.vregs[k] = reg(v[k]);
      address(i, o[1]);
    } else if (h == "red") {
      type();
      need(2);
      if (!has("global") || !has("add") ||
          (t != U32 && t != S32 && t != U64 && t != S64 && t != F32 &&
           t != F64))
        DIE("%s", i.text.c_str());
      i.op = RED;
      address(i, o[0]);
      i.b = operand(o[1], t);
    } else if (h == "atom") {
      type();
      need(4);
      if (!has("global") || !has("cas") || bytes(t) != 8)
        DIE("%s", i.text.c_str());
      i.op = CAS;
      i.d = reg(o[0]);
      address(i, o[1]);
      i.b = operand(o[2], t);
      i.c = operand(o[3], t);
    } else if (h == "setp") {
      type();
      static const map<string, Cmp> cs = {
          {"lt", LT}, {"le", LE}, {"gt", GT},   {"ge", GE},
          {"eq", EQ}, {"ne", NE}, {"neu", NEU}, {"nan", NAN_}};
      i.op = SETP;
      i.cmp = cs.at(m[1]);
      size_t bar = o[0].find('|');
      i.d = reg(trim(o[0].substr(0, bar)));
      if (bar != string::npos) i.d2 = reg(trim(o[0].substr(bar + 1)));
      i.a = operand(o[1], t);
      i.b = operand(o[2], t);
      if (has("and")) {
        need(4);
        if (o[3][0] == '!') DIE("%s", i.text.c_str());
        i.c = operand(o[3], PRED);
        i.vec = 2;
      } else
        need(3);
    } else if (h == "mma") {
      need(4);
      if (mn != "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" &&
          mn != "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32")
        DIE("%s", i.text.c_str());
      i.op = MMA;
      i.vec = has("bf16") ? 2 : 1;
      int* to[4] = {i.vregs, i.ma, i.mb, i.mc};
      size_t size[4] = {4, 4, 2, 4};
      for (int k = 0; k < 4; k++) {
        auto v = split(o[k].substr(1, o[k].size() - 2), ',');
        if (v.size() != size[k]) DIE("%s", i.text.c_str());
        for (size_t q = 0; q < size[k]; q++) to[k][q] = reg(v[q]);
      }
    } else if (mn == "cvt.rn.bf16x2.f32") {
      need(3);
      i.op = PACK;
      i.d = reg(o[0]);
      i.a = operand(o[1], F32);
      i.b = operand(o[2], F32);
    } else if (mn == "cvt.rna.tf32.f32") {
      need(2);
      i.op = TF;
      i.d = reg(o[0]);
      i.a = operand(o[1], F32);
    } else if (h == "cvt") {
      need(2);
      i.op = CVT;
      i.from = t;
      i.t = ty(m[m.size() - 2]);
      i.round = has("rzi") ? RZI : has("rni") ? RNI : RN;
      i.d = reg(o[0]);
      i.a = operand(o[1], i.from);
    } else if (h == "selp") {
      type();
      need(4);
      i.op = SELP;
      i.d = reg(o[0]);
      i.a = operand(o[1], t);
      i.b = operand(o[2], t);
      i.c = operand(o[3], PRED);
    } else {
      type();
      static const map<string, Op> ops = {
          {"mov", MOV},    {"add", ADD},  {"sub", SUB}, {"mul", MUL},
          {"mad", MAD},    {"fma", FMA},  {"div", DIV}, {"rem", REM},
          {"min", MIN_},   {"max", MAX_}, {"neg", NEG}, {"abs", ABS_},
          {"sqrt", SQRT_}, {"shl", SHL},  {"shr", SHR}, {"and", AND},
          {"or", OR},      {"xor", XOR}};
      auto q = ops.find(h);
      if (q == ops.end()) DIE("instruction %s", i.text.c_str());
      i.op = q->second;
      if (i.op == MUL && has("wide")) i.op = MULW;
      size_t n = i.op == MOV || i.op == NEG || i.op == ABS_ || i.op == SQRT_ ? 2
                 : i.op == MAD || i.op == FMA ? 4
                                              : 3;
      need(n);
      i.d = reg(o[0]);
      i.a = operand(o[1], t);
      if (n > 2) i.b = operand(o[2], (i.op == SHL || i.op == SHR) ? U32 : t);
      if (n > 3) i.c = operand(o[3], t);
    }
    e.code.push_back(i);
  }
  void body(const string& s) {
    string cur;
    for (size_t k = 0; k < s.size(); k++) {
      char c = s[k];
      if (c == ';') {
        statement(cur);
        cur = "";
      } else if (c == ':') {
        labels[trim(cur)] = e.code.size();
        cur = "";
      } else if ((c == '{' || c == '}') && trim(cur).empty())
        cur = "";
      else
        cur += c;
    }
    if (!trim(cur).empty()) DIE("left over: %s", cur.c_str());
    for (auto& f : fix) {
      if (!labels.count(f.second)) DIE("no label %s", f.second.c_str());
      e.code[f.first].target = labels[f.second];
    }
    Ins r;
    r.op = RET;
    e.code.push_back(r);
    e.nregs = FIRST + regs.size();
  }
};

static vector<Entry*> parse(const string& s) {
  vector<Entry*> out;
  size_t p = 0;
  while ((p = s.find(".entry", p)) != string::npos) {
    Parser q;
    size_t a = s.find('(', p), b = s.find(')', a), c = s.find('{', b);
    q.e.name = trim(s.substr(p + 6, a - p - 6));
    for (auto& x : split(s.substr(a + 1, b - a - 1), ','))
      q.e.params.push_back(trim(x.substr(x.rfind(' '))));
    int d = 0;
    size_t k = c;
    for (; k < s.size(); k++) {
      if (s[k] == '{') d++;
      if (s[k] == '}' && --d == 0) break;
    }
    q.body(s.substr(c + 1, k - c - 1));
    out.push_back(new Entry(q.e));
    p = k;
  }
  return out;
}

static map<u64, u64> allocs;
static u64 held = 0;
static const u64 TOTAL = 6ull << 30;
static u64 steps = 0, launches = 0;
static void inside(u64 at, int n, const Ins& i) {
  static thread_local u64 lo = 1, hi = 0;
  static thread_local u64 seen = 0;
  extern u64 version;
  if (seen == version && at >= lo && at + n <= hi) {
  } else {
    auto q = allocs.upper_bound(at);
    if (q == allocs.begin()) DIE("bad address in %s", i.text.c_str());
    --q;
    if (at + n > q->first + q->second)
      DIE("out of bounds by %llu: %s",
          (unsigned long long)(at + n - q->first - q->second), i.text.c_str());
    lo = q->first;
    hi = q->first + q->second;
    seen = version;
  }
  if (at % n) DIE("misaligned: %s", i.text.c_str());
}
u64 version = 0;

template <class T>
static inline T as(u64 v) {
  T t;
  memcpy(&t, &v, sizeof t);
  return t;
}
template <class T>
static inline u64 raw(T t) {
  u64 v = 0;
  memcpy(&v, &t, sizeof t);
  return v;
}
static u64 load(Ty t, const void* p) {
  switch (t) {
    case U8:
      return *(uint8_t*)p;
    case S8:
      return (u32)(s32) * (int8_t*)p;
    case U16:
    case F16:
      return *(uint16_t*)p;
    case S16:
      return (u32)(s32) * (int16_t*)p;
    case U32:
    case S32:
    case F32:
      return __atomic_load_n((u32*)p, __ATOMIC_RELAXED);
    default:
      return __atomic_load_n((u64*)p, __ATOMIC_RELAXED);
  }
}
static void store(Ty t, void* p, u64 v) {
  switch (bytes(t)) {
    case 1:
      *(uint8_t*)p = v;
      break;
    case 2:
      *(uint16_t*)p = v;
      break;
    case 4:
      __atomic_store_n((u32*)p, (u32)v, __ATOMIC_RELAXED);
      break;
    default:
      __atomic_store_n((u64*)p, v, __ATOMIC_RELAXED);
  }
}
template <class T>
static u64 arith(const Ins& i, u64 x, u64 y, u64 z) {
  T a = as<T>(x), b = as<T>(y), c = as<T>(z);
  constexpr bool fl = is_floating_point<T>::value;
  typedef typename conditional<fl, T,
                               typename make_unsigned<typename conditional<
                                   fl, int, T>::type>::type>::type W;
  switch (i.op) {
    case ADD:
      return raw<T>((T)((W)a + (W)b));
    case SUB:
      return raw<T>((T)((W)a - (W)b));
    case MUL:
      return raw<T>((T)((W)a * (W)b));
    case MAD:
      return raw<T>((T)((W)a * (W)b + (W)c));
    case NEG:
      return raw<T>((T)(fl ? (W)-a : (W)0 - (W)a));
    case DIV:
      if constexpr (fl)
        return raw<T>(a / b);
      else
        return raw<T>(b == 0                                ? (T)-1
                      : (is_signed<T>::value && b == (T)-1) ? (T)((W)0 - (W)a)
                                                            : (T)(a / b));
    case REM:
      if constexpr (!fl)
        return raw<T>(b == 0                                ? (T)-1
                      : (is_signed<T>::value && b == (T)-1) ? (T)0
                                                            : (T)(a % b));
      break;
    case FMA:
      if constexpr (fl) return raw<T>(fma(a, b, c));
      break;
    case SQRT_:
      if constexpr (fl) return raw<T>(sqrt(a));
      break;
    case ABS_:
      if constexpr (fl) return raw<T>(fabs(a));
      break;
    case MIN_:
      if constexpr (fl)
        return raw<T>(fmin(a, b));
      else
        return raw<T>(min(a, b));
    case MAX_:
      if constexpr (fl)
        return raw<T>(fmax(a, b));
      else
        return raw<T>(max(a, b));
    case SHR:
      if constexpr (!fl) {
        u32 n = y;
        int w = sizeof(T) * 8;
        return raw<T>(n >= (u32)w ? (a < 0 ? (T)-1 : (T)0) : (T)(a >> n));
      }
      break;
    default:
      break;
  }
  DIE("arithmetic: %s", i.text.c_str());
}
template <class T>
static bool compare(Cmp c, u64 x, u64 y) {
  T a = as<T>(x), b = as<T>(y);
  switch (c) {
    case LT:
      return a < b;
    case LE:
      return a <= b;
    case GT:
      return a > b;
    case GE:
      return a >= b;
    case EQ:
      return a == b;
    case NE:
      return a != b && a == a && b == b;
    case NEU:
      return a != b;
    default:
      return a != a || b != b;
  }
}
template <class T>
static T clampto(double v) {
  if (v != v) return 0;
  double lo = (double)numeric_limits<T>::min(),
         hi = (double)numeric_limits<T>::max();
  if (v <= lo) return numeric_limits<T>::min();
  if (v >= hi) return numeric_limits<T>::max();
  return (T)v;
}
static u64 convert(const Ins& i, u64 x) {
  Ty f = i.from, t = i.t;
  if (f == F32 || f == F64 || f == F16) {
    double v = f == F32   ? as<float>(x)
               : f == F64 ? as<double>(x)
                          : (double)as<_Float16>(x);
    if (i.round == RZI)
      v = trunc(v);
    else if (i.round == RNI)
      v = nearbyint(v);
    switch (t) {
      case F16:
        return raw<_Float16>(f == F64 ? (_Float16)v : (_Float16)(float)v);
      case F32:
        return raw<float>((float)v);
      case F64:
        return raw<double>(v);
      case S32:
        return raw<s32>(clampto<s32>(v));
      case U32:
        return raw<u32>(clampto<u32>(v));
      case S64:
        return raw<s64>(clampto<s64>(v));
      case U64:
        return raw<u64>(clampto<u64>(v));
      default:
        DIE("%s", i.text.c_str());
    }
  }
  bool sg = f == S32 || f == S64 || f == S8 || f == S16;
  s64 s = bytes(f) == 8 ? (s64)x
          : f == S32    ? (s64)(s32)x
          : f == S16    ? (int16_t)x
          : f == S8     ? (int8_t)x
          : f == U16    ? (uint16_t)x
          : f == U8     ? (uint8_t)x
                        : (s64)(u32)x;
  switch (t) {
    case F32:
      return raw<float>(sg ? (float)s : (float)(u64)s);
    case F64:
      return raw<double>(sg ? (double)s : (double)(u64)s);
    case F16:
      return raw<_Float16>(sg ? (_Float16)s : (_Float16)(u64)s);
    case U64:
    case S64:
      return s;
    case U32:
    case S32:
      return (u32)s;
    case U16:
    case S16:
      return (uint16_t)s;
    default:
      DIE("%s", i.text.c_str());
  }
}

// Rounds a float to one with fewer bits after the point, ties to even.
static u32 fewer(u32 x, int drop, bool away = false) {
  if ((x & 0x7F800000) == 0x7F800000) return (x & 0x7FFFFF) ? x | 0x400000 : x;
  u32 half = 1u << (drop - 1), mask = (1u << drop) - 1, low = x & mask;
  x &= ~mask;
  if (low > half || (low == half && (away || (x >> drop & 1)))) x += 1u << drop;
  return x;
}
// One instruction of a warp, by the layout in the PTX manual, 9.7.13.4.7 and 8.
static void mma(const Ins& i, u64* R, int n) {
  int per = i.vec, K = 8 * per;
  float A[16][16], B[16][8], C[16][8];
  auto part = [&](u32 w, int q) {
    return per == 1 ? as<float>((u64)w)
                    : as<float>((u64)(q ? w & 0xFFFF0000 : w << 16));
  };
  for (int l = 0; l < 32; l++) {
    u64* r = R + l * n;
    int g = l >> 2, t = l & 3;
    for (int k = 0; k < 4; k++)
      for (int q = 0; q < per; q++)
        A[g + 8 * (k & 1)][per * t + q + 4 * per * (k >> 1)] =
            part(r[i.ma[k]], q);
    for (int k = 0; k < 2; k++)
      for (int q = 0; q < per; q++)
        B[per * t + q + 4 * per * k][g] = part(r[i.mb[k]], q);
    for (int k = 0; k < 4; k++)
      C[g + 8 * (k >> 1)][2 * t + (k & 1)] = as<float>(r[i.mc[k]]);
  }
  for (int x = 0; x < 16; x++)
    for (int y = 0; y < 8; y++) {
      double v = C[x][y];
      for (int k = 0; k < K; k++) v += (double)A[x][k] * B[k][y];
      C[x][y] = v;
    }
  for (int l = 0; l < 32; l++) {
    u64* r = R + l * n;
    for (int k = 0; k < 4; k++)
      r[i.vregs[k]] =
          raw<float>(C[(l >> 2) + 8 * (k >> 1)][2 * (l & 3) + (k & 1)]);
  }
}

// By the manual, 9.7.13.4.15: matrix q has the rows at the addresses of threads
// 8 q to 8 q + 7; thread 4 g + t gets elements 2 t and 2 t + 1 of its row g, or
// of column g if it is transposed, in register q.
static void ldmatrix(const Ins& i, u64* R, int n, const vector<char>& sh) {
  uint16_t M[4][8][8];
  for (int l = 0; l < 32; l++) {
    u64 at = R[l * n + i.a.v] + i.off;
    if (at % 16 || at + 16 > sh.size())
      DIE("shared memory: %s", i.text.c_str());
    memcpy(M[l >> 3][l & 7], &sh[at], 16);
  }
  for (int l = 0; l < 32; l++)
    for (int q = 0; q < 4; q++) {
      int g = l >> 2, t = l & 3;
      auto e = [&](int x) { return (u32)(i.vec ? M[q][x][g] : M[q][g][x]); };
      R[l * n + i.vregs[q]] = e(2 * t) | e(2 * t + 1) << 16;
    }
}

static u64 run_block(const Entry& e, u32 block, u32 nb, u32 nt,
                     const vector<u64>& args, vector<u64>& R, vector<char>& sh,
                     vector<int>& pc) {
  u64 count = 0;
  int n = e.nregs;
  fill(R.begin(), R.end(), 0xDEADBEEFDEADBEEFull);
  fill(sh.begin(), sh.end(), 0xAB);
  fill(pc.begin(), pc.end(), 0);
  for (u32 t = 0; t < nt; t++) {
    u64* r = &R[t * n];
    r[TID] = t;
    r[CTAID] = block;
    r[NTID] = nt;
    r[NCTAID] = nb;
  }
  vector<char> waits(nt, 0);
  int live = nt;
  while (live) {
    int at_bar = 0;
    bool multiplied = false;
    for (u32 t = 0; t < nt; t++) {
      if (pc[t] < 0) continue;
      if (waits[t]) {
        at_bar++;
        continue;
      }
      u64* r = &R[t * n];
      int p = pc[t];
      for (;;) {
        const Ins& i = e.code[p];
        count++;
        if (i.guard >= 0 && (r[i.guard] == 0xDEADBEEFDEADBEEFull))
          DIE("unset guard: %s", i.text.c_str());
        if (i.guard >= 0 && (bool)(r[i.guard] & 1) == i.guard_not) {
          p++;
          continue;
        }
        auto V = [&](const Operand& o) { return o.reg ? r[o.v] : o.v; };
        if (i.op == BRA) {
          p = i.target;
          continue;
        }
        if (i.op == RET) {
          pc[t] = -1;
          live--;
          break;
        }
        if (i.op == BAR) {
          pc[t] = p + 1;
          waits[t] = 1;
          at_bar++;
          break;
        }
        if (i.op == MMA || i.op == LDM) {
          pc[t] = p;
          break;
        }
        switch (i.op) {
          case MOV:
            r[i.d] = V(i.a);
            if (bytes(i.t) == 4) r[i.d] = (u32)r[i.d];
            break;
          case LDP:
            r[i.vregs[0]] = load(i.t, &args[i.a.v]);
            break;
          case LDG: {
            u64 at = V(i.a) + i.off;
            int w = bytes(i.t);
            inside(at, w * i.vec, i);
            for (int k = 0; k < i.vec; k++)
              r[i.vregs[k]] = load(i.t, (void*)(at + k * w));
            break;
          }
          case STG: {
            u64 at = V(i.a) + i.off;
            int w = bytes(i.t);
            inside(at, w * i.vec, i);
            if (i.vec == 1)
              store(i.t, (void*)at, V(i.b));
            else
              for (int k = 0; k < i.vec; k++)
                store(i.t, (void*)(at + k * w), r[i.vregs[k]]);
            break;
          }
          case LDS:
          case STS: {
            u64 at = V(i.a) + i.off;
            int w = bytes(i.t);
            if (at + w * i.vec > sh.size() || at % (w * i.vec))
              DIE("shared memory: %s", i.text.c_str());
            if (i.op == STS && i.vec == 1)
              store(i.t, &sh[at], V(i.b));
            else if (i.op == STS)
              for (int k = 0; k < i.vec; k++)
                store(i.t, &sh[at + k * w], r[i.vregs[k]]);
            else
              for (int k = 0; k < i.vec; k++)
                r[i.vregs[k]] = load(i.t, &sh[at + k * w]);
            break;
          }
          case RED: {
            u64 at = V(i.a) + i.off;
            inside(at, bytes(i.t), i);
            u64 v = V(i.b);
            if (i.t == F32) {
              u32 old = __atomic_load_n((u32*)at, __ATOMIC_RELAXED), nw;
              do nw = raw<float>(as<float>(old) + as<float>(v));
              while (!__atomic_compare_exchange_n((u32*)at, &old, nw, false,
                                                  __ATOMIC_RELAXED,
                                                  __ATOMIC_RELAXED));
            } else if (i.t == F64) {
              u64 old = __atomic_load_n((u64*)at, __ATOMIC_RELAXED), nw;
              do nw = raw<double>(as<double>(old) + as<double>(v));
              while (!__atomic_compare_exchange_n((u64*)at, &old, nw, false,
                                                  __ATOMIC_RELAXED,
                                                  __ATOMIC_RELAXED));
            } else if (bytes(i.t) == 4)
              __atomic_fetch_add((u32*)at, (u32)v, __ATOMIC_RELAXED);
            else
              __atomic_fetch_add((u64*)at, v, __ATOMIC_RELAXED);
            break;
          }
          case CAS: {
            u64 at = V(i.a) + i.off;
            inside(at, 8, i);
            u64 old = V(i.b);
            __atomic_compare_exchange_n((u64*)at, &old, V(i.c), false,
                                        __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
            r[i.d] = old;
            break;
          }
          case AND:
            r[i.d] = V(i.a) & V(i.b);
            break;
          case OR:
            r[i.d] = V(i.a) | V(i.b);
            break;
          case XOR:
            r[i.d] = V(i.a) ^ V(i.b);
            break;
          case SHL: {
            u32 s = V(i.b);
            r[i.d] = bytes(i.t) == 4 ? (u32)(s > 31 ? 0 : (u32)V(i.a) << s)
                                     : (s > 63 ? 0 : V(i.a) << s);
            break;
          }
          case MULW:
            r[i.d] = i.t == S32 ? (u64)((s64)(s32)V(i.a) * (s64)(s32)V(i.b))
                                : (u64)(u32)V(i.a) * (u32)V(i.b);
            break;
          case PACK:
            r[i.d] =
                (fewer(V(i.a), 16) & 0xFFFF0000) | (fewer(V(i.b), 16) >> 16);
            break;
          case TF:
            r[i.d] = fewer(V(i.a), 13, true);
            break;
          case CVT:
            r[i.d] = convert(i, V(i.a));
            break;
          case SELP:
            r[i.d] = (V(i.c) & 1) ? V(i.a) : V(i.b);
            break;
          case SETP: {
            bool q;
            u64 a = V(i.a), b = V(i.b);
            switch (i.t) {
              case S32:
                q = compare<s32>(i.cmp, a, b);
                break;
              case U32:
                q = compare<u32>(i.cmp, a, b);
                break;
              case S64:
                q = compare<s64>(i.cmp, a, b);
                break;
              case U64:
                q = compare<u64>(i.cmp, a, b);
                break;
              case F32:
                q = compare<float>(i.cmp, a, b);
                break;
              case F64:
                q = compare<double>(i.cmp, a, b);
                break;
              default:
                DIE("%s", i.text.c_str());
            }
            bool also = i.vec == 2 ? (V(i.c) & 1) : true;
            r[i.d] = q && also;
            if (i.d2 >= 0) r[i.d2] = !q && also;
            break;
          }
          default: {
            u64 a = V(i.a), b = V(i.b), c = V(i.c);
            switch (i.t) {
              case S32:
                r[i.d] = arith<s32>(i, a, b, c);
                break;
              case U32:
                r[i.d] = arith<u32>(i, a, b, c);
                break;
              case S64:
                r[i.d] = arith<s64>(i, a, b, c);
                break;
              case U64:
                r[i.d] = arith<u64>(i, a, b, c);
                break;
              case F32:
                r[i.d] = arith<float>(i, a, b, c);
                break;
              case F64:
                r[i.d] = arith<double>(i, a, b, c);
                break;
              default:
                DIE("%s", i.text.c_str());
            }
          }
        }
        p++;
      }
    }
    for (u32 w = 0; w < nt; w += 32) {
      int p = -1;
      for (u32 t = w; t < min(w + 32, nt); t++)
        if (pc[t] >= 0 && !waits[t]) p = pc[t];
      if (p < 0) continue;
      const Ins& i = e.code[p];
      if (w + 32 > nt || i.guard >= 0)
        DIE("a partial warp: %s", i.text.c_str());
      for (u32 t = w; t < w + 32; t++)
        if (pc[t] != p || waits[t])
          DIE("a warp's threads differ: %s", i.text.c_str());
      if (i.op == MMA)
        mma(i, &R[w * n], n);
      else
        ldmatrix(i, &R[w * n], n, sh);
      count += 32;
      multiplied = true;
      for (u32 t = w; t < w + 32; t++) pc[t]++;
    }
    if (multiplied) continue;
    if (at_bar && at_bar != live)
      DIE("%s: some threads ended while others wait", e.name.c_str());
    fill(waits.begin(), waits.end(), 0);
  }
  return count;
}

static int dumped = 0;
extern "C" {
int cuInit(u32) {
  return 0;
}
int cuDeviceGet(s32* d, s32) {
  *d = 0;
  return 0;
}
int cuDevicePrimaryCtxRetain(u64* c, s32) {
  *c = 1;
  return 0;
}
int cuCtxSetCurrent(u64) {
  return 0;
}
int cuDeviceGetAttribute(s32* v, s32 what, s32) {
  *v = what == 16    ? 20
       : what == 75  ? 8
       : what == 102 ? !getenv("FAKE_CUDA_EXACT")
                     : 0;
  return 0;
}
int cuMemGetInfo_v2(u64* f, u64* t) {
  *t = TOTAL;
  *f = TOTAL - held;
  return 0;
}
int cuMemAlloc_v2(u64* p, u64 n) {
  if (!n) return 1;
  if (held + n > TOTAL) return 2;
  *p = (u64)aligned_alloc(512, (n + 511) & ~511ull);
  memset((void*)*p, 0xCD, n);
  allocs[*p] = n;
  held += n;
  version++;
  return 0;
}
int cuMemFree_v2(u64 p) {
  auto i = allocs.find(p);
  if (i == allocs.end()) DIE("free of what is not allocated");
  held -= i->second;
  allocs.erase(i);
  version++;
  free((void*)p);
  return 0;
}
static void range(u64 p, u64 n, const char* w) {
  auto q = allocs.upper_bound(p);
  if (q == allocs.begin()) DIE("%s: bad address", w);
  --q;
  u64 end = q->first + q->second;
  while (p + n > end) {
    ++q;
    if (q == allocs.end() || q->first != end) DIE("%s: beyond the end", w);
    end += q->second;
  }
}
// Pages: memory is a part of one file, mapped where it is wanted. Without
// FAKE_CUDA_EXACT accesses are checked by page, with it by allocation.
static int file = -1;
static u64 file_end = 0;
static bool busy = false;
static u64 unmaps = 0;
static map<u64, u64> mapped;
static const u64 PAGE = 2 << 20;
int cuMemAddressReserve(u64* p, u64 n, u64 align, u64, u64) {
  u64 a = (u64)mmap(0, n + align, PROT_NONE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  *p = (a + align - 1) / align * align;
  return 0;
}
int cuMemCreate(u64* h, u64 n, const s32* prop, u64 flags) {
  if (n != PAGE || prop[0] != 1 || prop[2] != 1 || flags) return 1;
  if (held + n > TOTAL) return 2;
  if (file < 0) file = memfd_create("gpu", 0);
  if (ftruncate(file, file_end + n)) DIE("ftruncate");
  void* m = mmap(0, n, PROT_WRITE, MAP_SHARED, file, file_end);
  memset(m, 0xCD, n);
  munmap(m, n);
  *h = 1 + file_end;
  file_end += n;
  held += n;
  return 0;
}
int cuMemMap(u64 p, u64 n, u64 off, u64 h, u64) {
  if (p % PAGE || n != PAGE || off) return 1;
  if (mapped.count(p)) DIE("mapped twice");
  for (auto& m : mapped)
    if (m.second == h) DIE("memory in two places");
  if (mmap((void*)p, n, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, file,
           h - 1) != (void*)p)
    DIE("mmap");
  mapped[p] = h;
  return 0;
}
int cuMemSetAccess(u64 p, u64 n, const s32* d, u64 c) {
  if (c != 1 || d[0] != 1 || d[1] || d[2] != 3) return 1;
  for (u64 q = p; q < p + n; q += PAGE) {
    if (!mapped.count(q)) DIE("access to what is not mapped");
    allocs[q] = PAGE;
  }
  version++;
  return 0;
}
int cuMemUnmap(u64 p, u64 n) {
  if (n != PAGE || !mapped.count(p)) DIE("unmap of what is not mapped");
  if (busy) DIE("unmap while kernels may run");
  mmap((void*)p, n, PROT_NONE,
       MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0);
  mapped.erase(p);
  allocs.erase(p);
  version++;
  unmaps++;
  return 0;
}
int cuMemRelease(u64 h) {
  if (fallocate(file, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, h - 1, PAGE))
    DIE("fallocate");
  held -= PAGE;
  return 0;
}
int cuMemcpyHtoD_v2(u64 d, const void* s, u64 n) {
  range(d, n, "HtoD");
  memcpy((void*)d, s, n);
  return 0;
}
int cuMemcpyDtoH_v2(void* d, u64 s, u64 n) {
  range(s, n, "DtoH");
  memcpy(d, (void*)s, n);
  return 0;
}
int cuMemcpyDtoD_v2(u64 d, u64 s, u64 n) {
  range(d, n, "DtoD");
  range(s, n, "DtoD");
  memmove((void*)d, (void*)s, n);
  return 0;
}
int cuMemsetD8_v2(u64 d, unsigned char v, u64 n) {
  range(d, n, "MemsetD8");
  memset((void*)d, v, n);
  return 0;
}
int cuModuleLoadData(u64* m, const char* ptx) {
  if (const char* dir = getenv("FAKE_CUDA_PTX")) {
    char f[500];
    snprintf(f, 500, "%s/%06d.ptx", dir, dumped++);
    FILE* o = fopen(f, "w");
    fputs(ptx, o);
    fclose(o);
  }
  auto v = new vector<Entry*>(parse(ptx));
  *m = (u64)v;
  return v->empty() ? 218 : 0;
}
int cuModuleGetFunction(u64* f, u64 m, const char* name) {
  for (Entry* e : *(vector<Entry*>*)m)
    if (e->name == name) {
      *f = (u64)e;
      return 0;
    }
  return 500;
}
int cuLaunchKernel(u64 f, u32 bx, u32, u32, u32 tx, u32, u32, u32, u64,
                   void** params, void*) {
  Entry& e = *(Entry*)f;
  if (!bx) return 1;
  launches++;
  busy = true;
  vector<u64> args;
  for (size_t i = 0; i < e.params.size(); i++) args.push_back(*(u64*)params[i]);
  u64 all = 0;
#pragma omp parallel reduction(+ : all)
  {
    vector<u64> R((size_t)e.nregs * tx);
    vector<char> sh(e.shared);
    vector<int> pc(tx);
#pragma omp for schedule(dynamic, 1)
    for (u32 b = 0; b < bx; b++)
      all += run_block(e, b, bx, tx, args, R, sh, pc);
  }
  steps += all;
  return 0;
}
int cuCtxSynchronize() {
  busy = false;
  return 0;
}
__attribute__((destructor)) static void bye() {
  if (getenv("FAKE_CUDA_STATS"))
    fprintf(stderr, "fakecuda: %llu launches, %llu instructions\n",
            (unsigned long long)launches, (unsigned long long)steps);
}
}
