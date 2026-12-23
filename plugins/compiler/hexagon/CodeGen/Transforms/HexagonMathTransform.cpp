// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Hexagon's version of iree-codegen-math-transform.
//
// It applies the same rewrites, f32 casts and polynomial approximations as
// IREE's pass, and adds expansions for vector ops that LLVM has no HVX lowering
// for: floor, ceil, trunc, roundeven, fma, fdiv, i32 to f32, and the
// broadcast of a scalar extended from f16 to f32.
//
// Scalars and vectors of less than half an HVX register are left to IREE's
// patterns: LLVM runs those on the scalar core, where the expansions would only
// add ops. So is every op on a target without 128-byte HVX, the only length
// LLVM has HVX float arithmetic for.
//
// Cost on a v79 device, in cycles per 128-byte vector, and largest error over
// random inputs with normal results, in ulp:
//
//   op           expansion                          f32           f16
//                                                   cycles  ulp   cycles  ulp
//   trunc        integer ops on the bits            11      0     9       0
//   floor, ceil                                     14      0     12      0
//   roundeven                                       35      0     16      0
//   fma          f32: multiply and add; f16: exact  10      (1)   10      0.5
//                product and sum in qfloat
//   fdiv         seed and Newton steps: 3 for f32,  40      1.9   46      0.51
//                2 for f16 in f32
//   exp          polynomial in qfloat: degree 5     27      2.2   64      0.51
//                for f32, 4 for f16 in f32
//   tanh         f32: IREE's polynomial; f16: a     95      7.1   113     0.57
//                ratio of polynomials in f32
//   erf          f32: IREE's polynomial; f16: a     113     5.9   154     0.57
//                degree 15 polynomial in f32
//
//   Not used:
//   roundeven    |x| + 2^23 in qfloat (2)           9       0
//   fma          f16 in f32                                       28      1
//   fdiv         2 Newton steps                     32      110
//                3 and a residual correction in     53      1.25
//                qf32
//   exp          degree 4                           32      43
//                degree 6                           32      1.1
//
//   (1) Rounded twice: under cancellation the error has no bound.
//   (2) No model has been seen to produce a vector f32 roundeven, so this
//       lowering is left out rather than added as an untested path. It can be
//       added if a model needs it.
//
// The other unused rows are the other side of a trade-off between precision
// and latency: each gives up too much of one for what it gains in the other.
// f16 fma in f32 is only the fallback before v79.
//
// LLVM's code, lane by lane, takes 2453 cycles for an f32 floor, 563 for an f32
// fdiv and 3278 for an f32 exp, and 2 to 15 times as many in f16.
//
// - exp and f16 fma need v79 for their intrinsics. Before it, exp takes IREE's
//   polynomial and f16 fma goes through f32.
// - exp flushes results below the normal range to zero.

#include "hexagon/CodeGen/Passes.h"
#include "hexagon/CodeGen/TargetConfig.h"
#include "iree/compiler/Codegen/Utils/Utils.h"
#include "iree/compiler/Dialect/HAL/IR/HALTypes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Math/Transforms/Passes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/bit.h"

#include <limits>

namespace mlir::iree_compiler::hexagon::codegen {

#define GEN_PASS_DEF_HEXAGONMATHTRANSFORMPASS
#include "hexagon/CodeGen/Passes.h.inc"

namespace {

using IPred = arith::CmpIPredicate;
using FPred = arith::CmpFPredicate;

constexpr int64_t kWordsPerVector = 32;

/// The type of a fixed-size f16 or f32 vector that LLVM puts in HVX registers:
/// it widens rows of half a register or more, and scalarizes shorter ones.
static VectorType getHvxFloatVector(Type type) {
  auto vectorType = dyn_cast<VectorType>(type);
  if (!vectorType || vectorType.isScalable() || vectorType.getRank() == 0) {
    return {};
  }
  Type element = vectorType.getElementType();
  if (!element.isF16() && !element.isF32()) {
    return {};
  }
  int64_t rowBits =
      vectorType.getShape().back() * element.getIntOrFloatBitWidth();
  return rowBits >= kWordsPerVector * 32 / 2 ? vectorType : VectorType();
}

/// The target's HVX version, or 0 if it has no HVX with 128-byte vectors.
static unsigned getHvxVersion(Operation *op) {
  auto target = IREE::HAL::ExecutableTargetAttr::lookup(op);
  DictionaryAttr config = target ? target.getConfiguration() : DictionaryAttr();
  if (!config || getConfigNativeVectorSize(config) != kWordsPerVector * 4) {
    return 0;
  }
  SmallVector<StringRef> features;
  getConfigCpuFeatures(config).value_or("").split(features, ',');
  unsigned version = 0;
  for (StringRef feature : features) {
    unsigned featureVersion;
    feature = feature.trim();
    if (feature.consume_front("+hvxv") &&
        !feature.getAsInteger(10, featureVersion)) {
      version = std::max(version, featureVersion);
    }
  }
  return version;
}

static Value extendToF32(OpBuilder &b, Location loc, Value x) {
  auto type = cast<VectorType>(x.getType()).clone(b.getF32Type());
  return arith::ExtFOp::create(b, loc, type, x, arith::FastMathFlagsAttr());
}

/// Builds elementwise ops on vectors of one float type and on their bits.
struct Lanes {
  OpBuilder &b;
  Location loc;
  VectorType floats, ints;
  unsigned width;
  int64_t mantissaBits, bias;

  Lanes(OpBuilder &b, Location loc, VectorType floats)
      : b(b), loc(loc), floats(floats) {
    auto element = cast<FloatType>(floats.getElementType());
    width = element.getWidth();
    ints = floats.clone(b.getIntegerType(width));
    mantissaBits = element.getFPMantissaWidth() - 1;
    bias = 1 - llvm::APFloat::semanticsMinExponent(element.getFloatSemantics());
  }

  Value i(int64_t value) const {
    llvm::APInt bits(width, static_cast<uint64_t>(value), /*isSigned=*/false,
                     /*implicitTrunc=*/true);
    return arith::ConstantOp::create(b, loc,
                                     DenseElementsAttr::get(ints, bits));
  }
  Value f(double value) const {
    return arith::ConstantOp::create(
        b, loc,
        DenseElementsAttr::get(floats,
                               b.getFloatAttr(floats.getElementType(), value)));
  }
  Value bits(Value x) const {
    return arith::BitcastOp::create(b, loc, ints, x);
  }
  Value toFloat(Value x) const {
    return arith::BitcastOp::create(b, loc, floats, x);
  }
  Value andi(Value x, Value y) const {
    return arith::AndIOp::create(b, loc, x, y);
  }
  Value ori(Value x, Value y) const {
    return arith::OrIOp::create(b, loc, x, y);
  }
  Value xori(Value x, Value y) const {
    return arith::XOrIOp::create(b, loc, x, y);
  }
  Value addi(Value x, Value y) const {
    return arith::AddIOp::create(b, loc, x, y);
  }
  Value subi(Value x, Value y) const {
    return arith::SubIOp::create(b, loc, x, y);
  }
  Value shr(Value x, Value y) const {
    return arith::ShRUIOp::create(b, loc, x, y);
  }
  Value mulf(Value x, Value y) const {
    return arith::MulFOp::create(b, loc, x, y);
  }
  Value addf(Value x, Value y) const {
    return arith::AddFOp::create(b, loc, x, y);
  }
  Value subf(Value x, Value y) const {
    return arith::SubFOp::create(b, loc, x, y);
  }
  Value cmp(IPred predicate, Value x, Value y) const {
    return arith::CmpIOp::create(b, loc, predicate, x, y);
  }
  Value cmp(FPred predicate, Value x, Value y) const {
    return arith::CmpFOp::create(b, loc, predicate, x, y);
  }
  Value select(Value condition, Value x, Value y) const {
    return arith::SelectOp::create(b, loc, condition, x, y);
  }

  int64_t signMask() const { return int64_t(1) << (width - 1); }
  int64_t fractionMask() const { return (int64_t(1) << mantissaBits) - 1; }
  int64_t oneBits() const { return bias << mantissaBits; }
  int64_t infBits() const { return (2 * bias + 1) << mantissaBits; }
};

//===----------------------------------------------------------------------===//
// Rounding to an integral value
//===----------------------------------------------------------------------===//

/// floor, ceil, trunc and roundeven of x on its bits u, with p mantissa bits
/// and unbiased exponent e:
///
///   e >= p          x is integral, an infinity or a NaN: x
///   0 <= e < p      m = (2^p - 1) >> e are the fraction bits. u & ~m rounds
///                   toward zero. Adding m first rounds away from zero, and
///                   adding half an integral unit, less one if the integral
///                   part is even, rounds to nearest even. The addition carries
///                   into the exponent where it must, since consecutive floats
///                   have consecutive bits.
///   e < 0, |x| < 1  a zero or a one of x's sign
///
/// Exact for every input, whatever HVX's float arithmetic does. The integral
/// part's low bit at e = 0 is the implicit one; the bit above the mantissa,
/// the exponent's lowest, is set there for every IEEE-like bias.
template <typename OpTy> struct ExpandRounding final : OpRewritePattern<OpTy> {
  using OpRewritePattern<OpTy>::OpRewritePattern;
  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    VectorType type = getHvxFloatVector(op.getType());
    if (!type) {
      return rewriter.notifyMatchFailure(op,
                                         "not a float vector in HVX registers");
    }
    constexpr bool isFloor = std::is_same_v<OpTy, math::FloorOp>;
    constexpr bool isCeil = std::is_same_v<OpTy, math::CeilOp>;
    constexpr bool isEven = std::is_same_v<OpTy, math::RoundEvenOp>;

    Lanes l(rewriter, op.getLoc(), type);
    Value zero = l.i(0);
    Value bits = l.bits(op.getOperand());
    Value magnitude = l.andi(bits, l.i(l.signMask() - 1));
    Value sign = l.andi(bits, l.i(l.signMask()));
    Value exponent = l.subi(l.shr(magnitude, l.i(l.mantissaBits)), l.i(l.bias));
    // A shift by the element width or more is poison.
    Value shift = arith::MinSIOp::create(
        rewriter, op.getLoc(),
        arith::MaxSIOp::create(rewriter, op.getLoc(), exponent, zero),
        l.i(l.mantissaBits));
    Value fraction = l.shr(l.i(l.fractionMask()), shift);

    Value one = l.ori(sign, l.i(l.oneBits()));
    Value big = bits, small = sign;
    if (isFloor || isCeil) {
      // floor moves negative values away from zero, ceil positive ones.
      Value away = l.cmp(isFloor ? IPred::slt : IPred::sge, bits, zero);
      big = l.select(away, l.addi(bits, fraction), bits);
      Value nonzero = l.cmp(IPred::ne, magnitude, zero);
      small =
          l.select(arith::AndIOp::create(rewriter, op.getLoc(), away, nonzero),
                   one, sign);
    } else if (isEven) {
      // half - 1 + odd; with no fraction bits both terms are zero or cleared.
      Value belowHalf = l.shr(fraction, l.i(1));
      Value unit = l.addi(fraction, l.i(1));
      Value odd =
          l.select(l.cmp(IPred::ne, l.andi(bits, unit), zero), l.i(1), zero);
      Value rounded = l.addi(bits, l.addi(belowHalf, odd));
      big = l.select(l.cmp(IPred::eq, fraction, zero), bits, rounded);
      // Above one half rounds to one; one half itself is a tie to zero.
      Value aboveHalf =
          l.cmp(IPred::sgt, magnitude,
                l.i(l.oneBits() - (int64_t(1) << l.mantissaBits)));
      small = l.select(aboveHalf, one, sign);
    }
    Value integral = l.andi(big, l.xori(fraction, l.i(-1)));
    rewriter.replaceOp(op, l.toFloat(l.select(l.cmp(IPred::slt, exponent, zero),
                                              small, integral)));
    return success();
  }
};

/// fma to a multiply and an add, f16 in f32, where the product is exact. An f32
/// fma is rounded twice; those that reach this pass come mostly from polynomial
/// approximations, whose own error is larger. Upstream's expansion of fma also
/// takes scalars, which have a native instruction.
struct ExpandFma final : OpRewritePattern<math::FmaOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(math::FmaOp op,
                                PatternRewriter &rewriter) const override {
    VectorType type = getHvxFloatVector(op.getType());
    if (!type) {
      return rewriter.notifyMatchFailure(op,
                                         "not a float vector in HVX registers");
    }
    Location loc = op.getLoc();
    Value a = op.getA(), b = op.getB(), c = op.getC();
    VectorType wide = type.clone(rewriter.getF32Type());
    if (type != wide) {
      a = extendToF32(rewriter, loc, a);
      b = extendToF32(rewriter, loc, b);
      c = extendToF32(rewriter, loc, c);
    }
    Value product =
        arith::MulFOp::create(rewriter, loc, a, b, op.getFastmathAttr());
    Value sum =
        arith::AddFOp::create(rewriter, loc, product, c, op.getFastmathAttr());
    if (type != wide) {
      sum = arith::TruncFOp::create(rewriter, loc, type, sum);
    }
    rewriter.replaceOp(op, sum);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// HVX intrinsics
//===----------------------------------------------------------------------===//

/// Splits the rows of an f16 or f32 vector into HVX registers, as the words its
/// intrinsics take.
struct HvxPieces {
  OpBuilder &b;
  Location loc;
  VectorType type, words, floats;
  int64_t lanes;
  SmallVector<std::pair<SmallVector<int64_t>, int64_t>> pieces;

  static int64_t lanesPerRegister(Type element) {
    return kWordsPerVector * 32 / element.getIntOrFloatBitWidth();
  }
  static bool supports(VectorType type) {
    if (!type || type.getRank() == 0) {
      return false;
    }
    Type element = type.getElementType();
    return (element.isF32() || element.isF16()) &&
           type.getShape().back() % lanesPerRegister(element) == 0;
  }
  HvxPieces(OpBuilder &b, Location loc, VectorType type)
      : b(b), loc(loc), type(type),
        words(VectorType::get({kWordsPerVector}, b.getI32Type())),
        lanes(lanesPerRegister(type.getElementType())) {
    floats = VectorType::get({lanes}, type.getElementType());
    ArrayRef<int64_t> rows = type.getShape().drop_back();
    for (int64_t r = 0, e = ShapedType::getNumElements(rows); r < e; ++r) {
      for (int64_t lane = 0; lane < type.getShape().back(); lane += lanes) {
        pieces.push_back({delinearize(r, computeStrides(rows)), lane});
      }
    }
  }
  Value get(Value value, size_t piece) const {
    auto &[row, lane] = pieces[piece];
    if (!row.empty()) {
      value = vector::ExtractOp::create(b, loc, value, row);
    }
    if (type.getShape().back() != lanes) {
      value = vector::ExtractStridedSliceOp::create(
          b, loc, value, ArrayRef<int64_t>{lane}, ArrayRef<int64_t>{lanes},
          ArrayRef<int64_t>{1});
    }
    return vector::BitCastOp::create(b, loc, words, value);
  }
  Value join(ArrayRef<Value> values) const {
    if (type == floats) {
      return vector::BitCastOp::create(b, loc, floats, values.front());
    }
    Value result = ub::PoisonOp::create(b, loc, type);
    for (auto [value, piece] : llvm::zip_equal(values, pieces)) {
      SmallVector<int64_t> offsets(piece.first);
      offsets.push_back(piece.second);
      result = vector::InsertStridedSliceOp::create(
          b, loc, vector::BitCastOp::create(b, loc, floats, value), result,
          offsets, ArrayRef<int64_t>{1});
    }
    return result;
  }
  /// The HVX intrinsic `llvm.hexagon.V6.<name>.128B`, on one register or, with
  /// `pair`, returning two.
  Value call(StringRef name, ValueRange operands, bool pair = false) const {
    Type result = pair ? VectorType::get({2 * kWordsPerVector}, b.getI32Type())
                       : Type(words);
    return LLVM::CallIntrinsicOp::create(
               b, loc, result,
               b.getStringAttr("llvm.hexagon.V6." + name + ".128B"), operands)
        .getResult(0);
  }
  /// The low and high register of a pair.
  Value half(Value pair, bool high) const {
    return vector::ExtractStridedSliceOp::create(
        b, loc, pair, ArrayRef<int64_t>{high ? kWordsPerVector : 0},
        ArrayRef<int64_t>{kWordsPerVector}, ArrayRef<int64_t>{1});
  }
  Value combine(Value low, Value high) const {
    SmallVector<int64_t> order =
        llvm::to_vector(llvm::seq<int64_t>(0, 2 * kWordsPerVector));
    return vector::ShuffleOp::create(b, loc, low, high, order);
  }
};

//===----------------------------------------------------------------------===//
// fma in qfloat (v79)
//===----------------------------------------------------------------------===//

/// f16 fma: x y as a qf32 pair is exact, z joins it as a qf32 pair, and one
/// conversion rounds the sum to f16, so the result is correctly rounded.
///
/// Today only IREE's polynomials create fma, and for f16 they compute in f32,
/// so no model reaches this pattern. Running those polynomials in f16 with
/// this fma might be faster; that is not measured.
struct ExpandFmaInQfloat final : OpRewritePattern<math::FmaOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(math::FmaOp op,
                                PatternRewriter &rewriter) const override {
    VectorType type = getHvxFloatVector(op.getType());
    if (!type || !type.getElementType().isF16() || !HvxPieces::supports(type)) {
      return rewriter.notifyMatchFailure(op, "not whole HVX vectors of f16");
    }
    Location loc = op.getLoc();
    HvxPieces pieces(rewriter, loc, type);
    Value one = arith::ConstantOp::create(
        rewriter, loc,
        DenseElementsAttr::get(pieces.words,
                               rewriter.getI32IntegerAttr(0x3C003C00)));
    SmallVector<Value> results;
    for (size_t piece = 0; piece < pieces.pieces.size(); ++piece) {
      Value product = pieces.call(
          "vmpy.qf32.hf",
          {pieces.get(op.getA(), piece), pieces.get(op.getB(), piece)},
          /*pair=*/true);
      Value addend = pieces.call(
          "vmpy.qf32.hf", {pieces.get(op.getC(), piece), one}, /*pair=*/true);
      Value low = pieces.call("vadd.qf32", {pieces.half(product, false),
                                            pieces.half(addend, false)});
      Value high = pieces.call(
          "vadd.qf32", {pieces.half(product, true), pieces.half(addend, true)});
      results.push_back(
          pieces.call("vconv.hf.qf32", {pieces.combine(low, high)}));
    }
    rewriter.replaceOp(op, pieces.join(results));
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Division
//===----------------------------------------------------------------------===//

struct DivisionConfig {
  /// Newton steps on the seed, which is off by at most 5%: two give 2^-17,
  /// enough for f16, and three f32's full precision.
  int newtonSteps;
  /// The divisor may be any f32: scale it where the seed or a Newton step would
  /// leave the normal range. An f16 never does.
  bool anyDivisor;
};

/// x / y as x times the reciprocal of y, from the integer seed
/// 0x7EF311C7 - bits(y) and Newton steps r = r (2 - y r). The last step is
/// r + r (1 - y r), whose small correction loses nothing to rounding: after
/// three steps the reciprocal of a power of two is exact. Two steps leave it
/// 2^-17 off, which rounding to f16 hides.
static Value buildDivision(OpBuilder &b, Location loc, Value x, Value y,
                           const DivisionConfig &config) {
  auto type = cast<VectorType>(x.getType());
  Lanes l(b, loc, type);
  if (config.anyDivisor) {
    // Scaling both keeps the quotient: by 1/16 from 2^125 on, where the seed is
    // not a normal float, and by 2^24 for a subnormal, whose reciprocal may
    // overflow.
    Value yMagnitude = l.andi(l.bits(y), l.i(0x7FFFFFFF));
    Value scale = l.select(l.cmp(IPred::ult, yMagnitude, l.i(0x00800000)),
                           l.f(0x1p24), l.f(1.0));
    scale = l.select(l.cmp(IPred::uge, yMagnitude, l.i(0x7E000000)),
                     l.f(0.0625), scale);
    x = l.mulf(x, scale);
    y = l.mulf(y, scale);
  }
  Value bits = l.bits(y);
  Value r = l.toFloat(l.subi(l.i(0x7EF311C7), bits));
  for (int step = 1; step < config.newtonSteps; ++step) {
    r = l.mulf(r, l.subf(l.f(2.0), l.mulf(y, r)));
  }
  r = l.addf(r, l.mulf(r, l.subf(l.f(1.0), l.mulf(y, r))));
  // The seeds of a zero and an infinity are meaningless. Their reciprocals are
  // an infinity and a zero of the same sign.
  Value magnitude = l.andi(bits, l.i(0x7FFFFFFF));
  Value sign = l.andi(bits, l.i(0x80000000));
  Value isInf = l.cmp(IPred::eq, magnitude, l.i(0x7F800000));
  Value isZero = l.cmp(IPred::eq, magnitude, l.i(0));
  r = l.select(isInf, l.toFloat(sign), r);
  r = l.select(isZero, l.toFloat(l.ori(sign, l.i(0x7F800000))), r);
  return l.mulf(x, r);
}

/// The reciprocals of a constant divisor, correctly rounded to `type`, if all
/// are normal numbers: a zero, an infinity or a NaN has no useful one, and a
/// reciprocal that overflows or is subnormal would lose what x / c keeps.
/// `exact` tells whether every reciprocal is exact, as for powers of two.
static std::optional<SmallVector<APFloat>>
getConstantReciprocals(DenseElementsAttr divisor, FloatType type, bool &exact) {
  SmallVector<APFloat> reciprocals;
  exact = true;
  for (APFloat c : divisor.getValues<APFloat>()) {
    bool losesInfo = false;
    // Only widens: the divisor has the operation's type, at most f32.
    c.convert(type.getFloatSemantics(), APFloat::rmNearestTiesToEven,
              &losesInfo);
    APFloat reciprocal = APFloat::getOne(type.getFloatSemantics());
    APFloat::opStatus status =
        reciprocal.divide(c, APFloat::rmNearestTiesToEven);
    if (!reciprocal.isNormal()) {
      return std::nullopt;
    }
    exact &= status == APFloat::opOK;
    reciprocals.push_back(reciprocal);
  }
  return reciprocals;
}

struct ExpandDivision final : OpRewritePattern<arith::DivFOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(arith::DivFOp op,
                                PatternRewriter &rewriter) const override {
    VectorType type = getHvxFloatVector(op.getType());
    if (!type) {
      return rewriter.notifyMatchFailure(op,
                                         "not a float vector in HVX registers");
    }
    Location loc = op.getLoc();
    // A constant divisor's reciprocal is computed here, correctly rounded, and
    // the division becomes one multiply. That is exact for an exact reciprocal,
    // a power of two. Otherwise x * (1 / c) can be one ulp off x / c, which is
    // still closer than the Newton steps folded on a constant, and an f16
    // division multiplies by the f32 reciprocal.
    DenseElementsAttr divisor;
    if (matchPattern(op.getRhs(), m_Constant(&divisor))) {
      auto elementType = cast<FloatType>(type.getElementType());
      bool exact = false;
      std::optional<SmallVector<APFloat>> reciprocals =
          getConstantReciprocals(divisor, elementType, exact);
      if (reciprocals && (exact || elementType.isF32())) {
        Value factor = arith::ConstantOp::create(
            rewriter, loc, DenseElementsAttr::get(type, *reciprocals));
        rewriter.replaceOpWithNewOp<arith::MulFOp>(op, op.getLhs(), factor,
                                                   op.getFastmathAttr());
        return success();
      }
      std::optional<SmallVector<APFloat>> wideReciprocals;
      if (!elementType.isF32()) {
        wideReciprocals =
            getConstantReciprocals(divisor, rewriter.getF32Type(), exact);
      }
      if (wideReciprocals) {
        Value factor = arith::ConstantOp::create(
            rewriter, loc,
            DenseElementsAttr::get(type.clone(rewriter.getF32Type()),
                                   *wideReciprocals));
        Value product = arith::MulFOp::create(
            rewriter, loc, extendToF32(rewriter, loc, op.getLhs()), factor,
            op.getFastmathAttr());
        rewriter.replaceOpWithNewOp<arith::TruncFOp>(op, type, product);
        return success();
      }
    }
    if (type.getElementType().isF32()) {
      rewriter.replaceOp(op, buildDivision(rewriter, loc, op.getLhs(),
                                           op.getRhs(), {3, true}));
      return success();
    }
    Value x = extendToF32(rewriter, loc, op.getLhs());
    Value y = extendToF32(rewriter, loc, op.getRhs());
    Value q = buildDivision(rewriter, loc, x, y, {2, false});
    rewriter.replaceOpWithNewOp<arith::TruncFOp>(op, type, q);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// f16 tanh and erf
//===----------------------------------------------------------------------===//

/// Minimax fits for f16 results over the clamped range, in x^2. IREE's f32
/// approximations are accurate far beyond what f16 needs.
constexpr float kTanhNumerator[] = {0x1.fffc50p-1f, 0x1.a9a71cp-4f,
                                    0x1.7944c4p-11f};
constexpr float kTanhDenominator[] = {1.0f, 0x1.bf8db8p-2f, 0x1.b384d8p-7f};
constexpr float kErf[] = {0x1.20dadcp+0f,  -0x1.8080b8p-2f, 0x1.c6dd0ep-4f,
                          -0x1.97167ap-6f, 0x1.0874d2p-8f,  -0x1.cee262p-12f,
                          0x1.df3e36p-16f, -0x1.b58586p-21f};

static Value buildPolynomial(const Lanes &l, Value u, ArrayRef<float> c) {
  Value p = l.f(c.back());
  for (float coefficient : llvm::reverse(c.drop_back())) {
    p = l.addf(l.mulf(p, u), l.f(coefficient));
  }
  return p;
}

/// f16 tanh and erf in f32: x times a polynomial in x^2 for erf, or a ratio of
/// two for tanh, with x clamped to where f16 results reach one.
template <typename OpTy>
struct ExpandF16OddFunction final : OpRewritePattern<OpTy> {
  using OpRewritePattern<OpTy>::OpRewritePattern;
  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    VectorType type = getHvxFloatVector(op.getType());
    if (!type || !type.getElementType().isF16()) {
      return rewriter.notifyMatchFailure(op,
                                         "not an f16 vector in HVX registers");
    }
    constexpr bool isTanh = std::is_same_v<OpTy, math::TanhOp>;
    Location loc = op.getLoc();
    Value x = extendToF32(rewriter, loc, op.getOperand());
    Lanes l(rewriter, loc, cast<VectorType>(x.getType()));
    double bound = isTanh ? 4.5 : 2.7;
    Value clamped = l.select(l.cmp(FPred::OGT, x, l.f(bound)), l.f(bound), x);
    clamped =
        l.select(l.cmp(FPred::OLT, clamped, l.f(-bound)), l.f(-bound), clamped);
    Value u = l.mulf(clamped, clamped);
    Value result;
    if (isTanh) {
      Value numerator = l.mulf(buildPolynomial(l, u, kTanhNumerator), clamped);
      result =
          buildDivision(rewriter, loc, numerator,
                        buildPolynomial(l, u, kTanhDenominator), {2, false});
    } else {
      result = l.mulf(buildPolynomial(l, u, kErf), clamped);
    }
    result = arith::TruncFOp::create(rewriter, loc, type, result);
    // HVX compares only ordered below v81: keep a NaN by its bits.
    Lanes h(rewriter, loc, type);
    Value magnitude = h.andi(h.bits(op.getOperand()), h.i(h.signMask() - 1));
    rewriter.replaceOp(op,
                       h.select(h.cmp(IPred::ugt, magnitude, h.i(h.infBits())),
                                op.getOperand(), result));
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Exponential
//===----------------------------------------------------------------------===//

struct ExpConfig {
  /// p(r) ~ e^r for |r| <= ln(2) / 2: coefficients of r, r^2, ... after
  /// p(0) = 1, minimax for the relative error and rounded to f32.
  ArrayRef<float> coefficients;
  /// Round every step of the polynomial to f32. v79 loses bits multiplying
  /// unnormalized qf32 sums, which only f32 results show.
  bool roundSteps;
};

// Truncation error in units of 2^-23: 24 (0.003 of f16's) and 0.8. The
// degree 5 coefficients are those of XNNPACK's f32 exp (rr2_p5).
constexpr float kExpDegree4[] = {0x1.fffba6p-1f, 0x1.0003f8p-1f, 0x1.57cf2ap-3f,
                                 0x1.5412e8p-5f};
constexpr float kExpDegree5[] = {0x1.fffff6p-1f, 0x1.fffdc6p-2f, 0x1.555a80p-3f,
                                 0x1.573a1ap-5f, 0x1.0f9f9cp-7f};

/// e^x = 2^n p(r): n = round(x log2(e)), read from the low bits of
/// x log2(e) + 1.5 * 2^23, and r = x - n ln(2), with ln(2) in two parts so the
/// high one's product is exact. n is added to the exponent of p(r). Results
/// below 2^-126 are zero, above the largest float an infinity, and a NaN stays.
static Value buildExp(OpBuilder &b, Location loc, Value x,
                      const ExpConfig &config) {
  auto type = cast<VectorType>(x.getType());
  HvxPieces pieces(b, loc, type);
  Lanes l(b, loc, VectorType::get({kWordsPerVector}, b.getF32Type()));
  auto scalar = [&](float value) -> Value {
    return arith::ConstantOp::create(
        b, loc, b.getI32IntegerAttr(llvm::bit_cast<int32_t>(value)));
  };
  auto words = [&](float value) {
    return l.i(llvm::bit_cast<uint32_t>(value));
  };
  auto toIEEE = [&](Value qf32) {
    return pieces.call("vconv.sf.qf32", {qf32});
  };

  ArrayRef<float> c = config.coefficients;
  Value magic = words(0x1.8p23f);
  SmallVector<Value> results;
  for (size_t piece = 0; piece < pieces.pieces.size(); ++piece) {
    Value xWords = pieces.get(x, piece);
    Value t = toIEEE(pieces.call(
        "vadd.qf32.mix",
        {pieces.call("vmpy.rt.sf", {xWords, scalar(0x1.715476p+0f)}), magic}));
    // -n from t's bits, since t - 1.5 * 2^23 in qfloat may keep t's
    // unrounded value.
    Value minusN = pieces.call("vconv.sf.w", {l.subi(magic, t)});
    Value high = pieces.call("vmpy.rt.sf", {minusN, scalar(0x1.62e4p-1f)});
    Value low = pieces.call("vmpy.rt.sf", {minusN, scalar(0x1.7f7d1cp-20f)});
    Value sum = pieces.call(
        "vadd.qf32", {pieces.call("vadd.qf32.mix", {high, xWords}), low});
    Value r = toIEEE(sum);
    Value p = pieces.call("vadd.qf32.mix",
                          {pieces.call("vmpy.rt.sf", {r, scalar(c.back())}),
                           words(c[c.size() - 2])});
    for (int64_t k = static_cast<int64_t>(c.size()) - 3; k >= -1; --k) {
      Value product = config.roundSteps
                          ? pieces.call("vmpy.qf32.sf", {toIEEE(p), r})
                          : pieces.call("vmpy.qf32", {p, sum});
      p = pieces.call("vadd.qf32.mix", {product, words(k < 0 ? 1.0f : c[k])});
    }
    results.push_back(
        l.addi(toIEEE(p), arith::ShLIOp::create(b, loc, t, l.i(23))));
  }

  Lanes all(b, loc, type);
  Value result = pieces.join(results);
  result = all.select(all.cmp(FPred::OGT, x, all.f(0x1.62e42ep+6f)),
                      all.f(std::numeric_limits<float>::infinity()), result);
  result = all.select(all.cmp(FPred::OLT, x, all.f(-0x1.5d589ep+6f)),
                      all.f(0.0), result);
  // Below v81 HVX compares floats only ordered, so test a NaN on its bits.
  Value magnitude = all.andi(all.bits(x), all.i(0x7FFFFFFF));
  return all.select(all.cmp(IPred::ugt, magnitude, all.i(0x7F800000)), x,
                    result);
}

struct ExpandExp final : OpRewritePattern<math::ExpOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(math::ExpOp op,
                                PatternRewriter &rewriter) const override {
    VectorType type = getHvxFloatVector(op.getType());
    if (!type) {
      return rewriter.notifyMatchFailure(op,
                                         "not a float vector in HVX registers");
    }
    VectorType wide = type.clone(rewriter.getF32Type());
    if (!HvxPieces::supports(wide)) {
      return rewriter.notifyMatchFailure(op, "not whole HVX vectors of f32");
    }
    Location loc = op.getLoc();
    if (type == wide) {
      ExpConfig config{kExpDegree5, /*roundSteps=*/true};
      rewriter.replaceOp(op, buildExp(rewriter, loc, op.getOperand(), config));
      return success();
    }
    Value x = extendToF32(rewriter, loc, op.getOperand());
    Value result =
        buildExp(rewriter, loc, x, {kExpDegree4, /*roundSteps=*/false});
    rewriter.replaceOpWithNewOp<arith::TruncFOp>(op, type, result);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Conversions to f32
//===----------------------------------------------------------------------===//

/// i32 to f32 with the native instruction (v73), which rounds to nearest even.
/// LLVM emulates it with about 25 integer instructions.
struct ExpandIntToFloat final : OpRewritePattern<arith::SIToFPOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(arith::SIToFPOp op,
                                PatternRewriter &rewriter) const override {
    VectorType type = getHvxFloatVector(op.getType());
    if (!type || !type.getElementType().isF32() ||
        !getElementTypeOrSelf(op.getIn().getType()).isInteger(32) ||
        !HvxPieces::supports(type)) {
      return rewriter.notifyMatchFailure(op,
                                         "not whole HVX vectors, i32 to f32");
    }
    HvxPieces pieces(rewriter, op.getLoc(), type);
    SmallVector<Value> results;
    for (size_t piece = 0; piece < pieces.pieces.size(); ++piece) {
      results.push_back(
          pieces.call("vconv.sf.w", {pieces.get(op.getIn(), piece)}));
    }
    rewriter.replaceOp(op, pieces.join(results));
    return success();
  }
};

/// broadcast(extf(x)) for a single f16 `x`: broadcasts first and extends in
/// HVX, as LLVM does for vectors. For the scalar it calls a library function,
/// and spills all HVX registers around the call. It would also turn an extf of
/// the broadcast back into that, so this uses the intrinsics.
struct ExtendAfterBroadcast final : OpRewritePattern<vector::BroadcastOp> {
  using Base::Base;
  LogicalResult matchAndRewrite(vector::BroadcastOp op,
                                PatternRewriter &rewriter) const override {
    VectorType type = getHvxFloatVector(op.getType());
    auto ext = op.getSource().getDefiningOp<arith::ExtFOp>();
    if (!type || !type.getElementType().isF32() || !HvxPieces::supports(type) ||
        !ext || !getElementTypeOrSelf(ext.getIn().getType()).isF16()) {
      return rewriter.notifyMatchFailure(op, "not a broadcast of f16 to f32");
    }
    auto source = dyn_cast<VectorType>(ext.getIn().getType());
    // The new broadcast targets a single rank-one HVX register.
    if (source && (source.isScalable() || source.getRank() > 1 ||
                   source.getNumElements() != 1)) {
      return rewriter.notifyMatchFailure(op,
                                         "cannot splat into one HVX vector");
    }
    Location loc = op.getLoc();
    HvxPieces pieces(rewriter, loc, type);
    auto halves = VectorType::get({2 * kWordsPerVector}, rewriter.getF16Type());
    Value splat = vector::BitCastOp::create(
        rewriter, loc, pieces.words,
        vector::BroadcastOp::create(rewriter, loc, halves, ext.getIn()));
    Value one = arith::ConstantOp::create(
        rewriter, loc,
        DenseElementsAttr::get(pieces.words,
                               rewriter.getI32IntegerAttr(0x3C003C00)));
    Value product = pieces.call("vmpy.qf32.hf", {splat, one}, /*pair=*/true);
    Value extended =
        pieces.call("vconv.sf.qf32", {pieces.half(product, false)});
    rewriter.replaceOp(
        op, pieces.join(SmallVector<Value>(pieces.pieces.size(), extended)));
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pass
//===----------------------------------------------------------------------===//

/// What iree-codegen-math-transform does on a target that is neither ROCm nor
/// WebGPU and has no native roundeven.
static void populateIreeMathPatterns(RewritePatternSet &patterns) {
  math::populateExpansionPatterns(patterns, {"tan", "sinh", "cosh", "asinh",
                                             "acosh", "atanh", "powf", "fpowi",
                                             "exp2", "roundeven"});
  populateMathF32ExpansionPatterns(patterns, [](StringRef name) {
    return llvm::is_contained({"math.atan", "math.atan2", "math.tanh",
                               "math.log", "math.log2", "math.log1p",
                               "math.erf", "math.exp", "math.expm1",
                               "math.cbrt", "math.sin", "math.cos"},
                              name);
  });
  populateMathPolynomialApproximationPatterns(patterns, [](StringRef name) {
    return llvm::is_contained(
        {"math.atan", "math.atan2", "math.tanh", "math.log", "math.log2",
         "math.log1p", "math.erf", "math.asin", "math.acos", "math.exp",
         "math.expm1", "math.cbrt", "math.sin", "math.cos"},
        name);
  });
}

class HexagonMathTransformPass final
    : public impl::HexagonMathTransformPassBase<HexagonMathTransformPass> {
public:
  using Base::Base;

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    RewritePatternSet patterns(context);
    populateIreeMathPatterns(patterns);
    // HVX has float arithmetic from v68 on.
    unsigned hvxVersion = getHvxVersion(getOperation());
    if (expandVectorMath && hvxVersion >= 68) {
      // Ahead of IREE's patterns where both match.
      PatternBenefit first = 2;
      patterns
          .add<ExpandRounding<math::FloorOp>, ExpandRounding<math::CeilOp>,
               ExpandRounding<math::TruncOp>, ExpandRounding<math::RoundEvenOp>,
               ExpandFma, ExpandF16OddFunction<math::TanhOp>,
               ExpandF16OddFunction<math::ErfOp>>(context, first);
      patterns.add<ExpandDivision>(context, first);
      patterns.add<ExtendAfterBroadcast>(context, first);
      if (hvxVersion >= 73) {
        patterns.add<ExpandIntToFloat>(context, first);
      }
      // The expansions in qfloat use HVX intrinsics, measured on v79.
      if (hvxVersion >= 79) {
        patterns.add<ExpandExp>(context, first);
        patterns.add<ExpandFmaInQfloat>(context, first.getBenefit() + 1);
      }
    }
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      return signalPassFailure();
    }
  }
};

} // namespace
} // namespace mlir::iree_compiler::hexagon::codegen
