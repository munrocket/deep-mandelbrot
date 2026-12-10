(function () {
    'use strict';

    /* !
     * Copyright (c) 1996, 2026, Oracle and/or its affiliates. All rights reserved.
     * DO NOT ALTER OR REMOVE COPYRIGHT NOTICES OR THIS FILE HEADER.
     *
     * This code is free software; you can redistribute it and/or modify it
     * under the terms of the GNU General Public License version 2 only, as
     * published by the Free Software Foundation.  Oracle designates this
     * particular file as subject to the "Classpath" exception as provided
     * by Oracle in the LICENSE file that accompanied this code.
     *
     * This code is distributed in the hope that it will be useful, but WITHOUT
     * ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
     * FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
     * version 2 for more details (a copy is included in the LICENSE file that
     * accompanied this code).
     *
     * You should have received a copy of the GNU General Public License version
     * 2 along with this work; if not, write to the Free Software Foundation,
     * Inc., 51 Franklin St, Fifth Floor, Boston, MA 02110-1301 USA.
     *
     * Please contact Oracle, 500 Oracle Parkway, Redwood Shores, CA 94065 USA
     * or visit www.oracle.com if you need additional information or have any
     * questions.
     */
    /* !
     * Portions Copyright IBM Corporation, 2001. All Rights Reserved.
     */
    /* !
     * @license
     * MODIFICATION NOTICE
     *
     * This file is not the original OpenJDK source. It is a translation of
     * java.math.BigDecimal from OpenJDK into TypeScript, first published in 2021
     * and modified continuously since.
     *
     * Translation and modifications:
     *   Copyright (c) 2021-2026 Serkan Ozel and bigdecimal.js contributors.
     *
     * As a derivative work of the OpenJDK source whose notices appear above, this
     * file is distributed under the same terms. The copyright holders of this
     * library extend the "Classpath" exception designated by Oracle to this
     * version: you may link this library with independent modules and distribute
     * the result under terms of your choice, without those modules becoming
     * subject to the GPL. The full exception text is in the LICENSE file.
     *
     * SPDX-License-Identifier: GPL-2.0-only WITH Classpath-exception-2.0
     *
     * See PROVENANCE.md for the derivation and licensing history.
     *
     * Note on the comment delimiters: each block above opens with the esbuild
     * "legal comment" marker so that the notices survive minification into the UMD
     * bundle. Only the delimiter differs from upstream; the notice text is verbatim.
     */
    /**
     * Specifies a `rounding policy` for numerical operations capable
     * of discarding precision. Each rounding mode indicates how the least
     * significant returned digit of a rounded result is to be calculated.
     * If fewer digits are returned than the digits needed to represent
     * the exact numerical result, the discarded digits will be referred
     * to as the `discarded fraction` regardless the digits'
     * contribution to the value of the number.  In other words,
     * considered as a numerical value, the discarded fraction could have
     * an absolute value greater than one.
     *
     * Each rounding mode description includes a table listing how
     * different two-digit decimal values would round to a one digit
     * decimal value under the rounding mode in question. The result
     * column in the tables could be gotten by creating a
     * `BigDecimal` number with the specified value, forming a
     * {@link MathContext} object with the proper settings
     * (`precision` set to `1`, and the `roundingMode` set to the rounding
     * mode in question), and calling {@link BigDecimal.round | round} on
     * this number with the proper `MathContext`.  A summary table showing the results
     * of these rounding operations for all rounding modes appears below.
     *
     * | Input | UP | DOWN | CEILING | FLOOR | HALF_UP | HALF_DOWN | HALF_EVEN | UNNECESSARY |
     * | --- | --- | --- | --- | --- | --- | --- | --- | --- |
     * | 5.5 | 6 | 5 | 6 | 5 | 6 | 5 | 6 | RangeError |
     * | 2.5 | 3 | 2 | 3 | 2 | 3 | 2 | 2 | RangeError |
     * | 1.6 | 2 | 1 | 2 | 1 | 2 | 2 | 2 | RangeError |
     * | 1.1 | 2 | 1 | 2 | 1 | 1 | 1 | 1 | RangeError |
     * | 1.0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
     * | -1.0 | -1 | -1 | -1 | -1 | -1 | -1 | -1 | -1 |
     * | -1.1 | -2 | -1 | -1 | -2 | -1 | -1 | -1 | RangeError |
     * | -1.6 | -2 | -1 | -1 | -2 | -2 | -2 | -2 | RangeError |
     * | -2.5 | -3 | -2 | -2 | -3 | -3 | -2 | -2 | RangeError |
     * | -5.5 | -6 | -5 | -5 | -6 | -6 | -5 | -6 | RangeError |
     *
     */
    var RoundingMode;
    (function (RoundingMode) {
        /**
         * Rounding mode to round away from zero.  Always increments the
         * digit prior to a non-zero discarded fraction.  Note that this
         * rounding mode never decreases the magnitude of the calculated
         * value.
         */
        RoundingMode[RoundingMode["UP"] = 0] = "UP";
        /**
         * Rounding mode to round towards zero.  Never increments the digit
         * prior to a discarded fraction (i.e., truncates).  Note that this
         * rounding mode never increases the magnitude of the calculated value.
         * This mode corresponds to the IEEE 754-2019 rounding-direction
         * attribute "roundTowardZero".
         */
        RoundingMode[RoundingMode["DOWN"] = 1] = "DOWN";
        /**
         * Rounding mode to round towards positive infinity.  If the
         * result is positive, behaves as for `RoundingMode.UP`;
         * if negative, behaves as for `RoundingMode.DOWN`.  Note
         * that this rounding mode never decreases the calculated value.
         * This mode corresponds to the IEEE 754-2019 rounding-direction
         * attribute "roundTowardPositive".
         */
        RoundingMode[RoundingMode["CEILING"] = 2] = "CEILING";
        /**
         * Rounding mode to round towards negative infinity.  If the
         * result is positive, behave as for `RoundingMode.DOWN`;
         * if negative, behave as for `RoundingMode.UP`.  Note that
         * this rounding mode never increases the calculated value.
         * This mode corresponds to the IEEE 754-2019 rounding-direction
         * attribute "roundTowardNegative".
         */
        RoundingMode[RoundingMode["FLOOR"] = 3] = "FLOOR";
        /**
         * Rounding mode to round towards "nearest neighbor"
         * unless both neighbors are equidistant, in which case round up.
         * Behaves as for `RoundingMode.UP` if the discarded
         * fraction is &ge; 0.5; otherwise, behaves as for
         * `RoundingMode.DOWN`.  Note that this is the rounding
         * mode commonly taught at school.
         * This mode corresponds to the IEEE 754-2019 rounding-direction
         * attribute "roundTiesToAway".
         */
        RoundingMode[RoundingMode["HALF_UP"] = 4] = "HALF_UP";
        /**
         * Rounding mode to round towards "nearest neighbor"
         * unless both neighbors are equidistant, in which case round
         * down.  Behaves as for `RoundingMode.UP` if the discarded
         * fraction is &gt; 0.5; otherwise, behaves as for
         * `RoundingMode.DOWN`.
         */
        RoundingMode[RoundingMode["HALF_DOWN"] = 5] = "HALF_DOWN";
        /**
         * Rounding mode to round towards the "nearest neighbor"
         * unless both neighbors are equidistant, in which case, round
         * towards the even neighbor.  Behaves as for
         * `RoundingMode.HALF_UP` if the digit to the left of the
         * discarded fraction is odd; behaves as for
         * `RoundingMode.HALF_DOWN` if it's even.  Note that this
         * is the rounding mode that statistically minimizes cumulative
         * error when applied repeatedly over a sequence of calculations.
         * It is sometimes known as "Banker's rounding," and is
         * chiefly used in the USA.
         * This mode corresponds to the IEEE 754-2019 rounding-direction
         * attribute "roundTiesToEven".
         */
        RoundingMode[RoundingMode["HALF_EVEN"] = 6] = "HALF_EVEN";
        /**
         * Rounding mode to assert that the requested operation has an exact
         * result, hence no rounding is necessary.  If this rounding mode is
         * specified on an operation that yields an inexact result, an
         * `RangeError` is thrown.
         */
        RoundingMode[RoundingMode["UNNECESSARY"] = 7] = "UNNECESSARY";
    })(RoundingMode || (RoundingMode = {}));
    /**
     * Immutable objects which encapsulate the context settings which
     * describe certain rules for numerical operators, such as those
     * implemented by the {@link BigDecimal} class.
     *
     * The base-independent settings are:
     *
     * * precision: the number of digits to be used for an operation; results are
     * rounded to this precision
     * * roundingMode: a {@link RoundingMode} object which specifies the algorithm to be
     * used for rounding.
     *
     * Sample Usage:
     * ```javascript
     * const { Big, MC, RoundingMode } = require('bigdecimal.js');
     *
     * const x = Big('1');
     * const y = Big('3');
     *
     * const res1 = x.divideWithMathContext(y, new MC(3));
     * console.log(res1.toString()); // 0.333
     *
     * // You can also use without `new` operator
     * const res2 = x.divideWithMathContext(y, MC(3, RoundingMode.UP));
     * console.log(res2.toString()); // 0.334
     *
     * try {
     *     x.divide(y);
     *     // throws since full precision is requested but it is not possible
     * } catch (e) {
     *     console.log(e); // RangeError: Non-terminating decimal expansion; no exact representable decimal result.
     * }
     * ```
     */
    class MathContext {
        constructor(precision, roundingMode = MathContext.DEFAULT_ROUNDINGMODE) {
            // Java's precision is an int, so anything non-integral is malformed. Guarding here rather
            // than at each call site is what matters: a fractional precision makes the precision-reduction
            // loops in round()/sqrt() (which step by whole digits) never reach their target and spin forever.
            if (!Number.isInteger(precision)) {
                throw new RangeError(`MathContext precision must be an integer: ${precision}`);
            }
            else if (precision < 0) {
                throw new RangeError('MathContext precision cannot be less than 0');
                // 2147483647 inlined rather than BigDecimal.MAX_INT_VALUE: it is private, and MathContext's
                // static constants below initialise before BigDecimal exists.
            }
            else if (precision > 2147483647) {
                throw new RangeError(`MathContext precision is out of the 32-bit integer range: ${precision}`);
            }
            else if (!Number.isInteger(roundingMode) ||
                roundingMode < RoundingMode.UP || roundingMode > RoundingMode.UNNECESSARY) {
                // Not a `RoundingMode[roundingMode]` lookup: that is an index, so NaN, 4.5, null and
                // the string '4' all miss every key or hit the reverse mapping, and previously either
                // threw the wrong error or were stored verbatim.
                throw new RangeError(`RoundingMode is invalid: ${String(roundingMode)}`);
            }
            this.precision = precision;
            this.roundingMode = roundingMode;
            // Frozen on every instance, not just the shared constants. `readonly` is erased at
            // runtime, so an ordinary context could be mutated after construction — reintroducing a
            // fractional precision that makes the reduction loops in round()/sqrt() never terminate.
            // Freezing here is also what lets normalizeMathContext() treat "frozen instance of
            // MathContext" as proof the values were validated.
            Object.freeze(this);
        }
    }
    /** @internal */
    MathContext.DEFAULT_ROUNDINGMODE = RoundingMode.HALF_UP;
    /**
     * A `MathContext` object whose settings have the values
     * required for unlimited precision arithmetic.
     * The values of the settings are: `precision=0 roundingMode=HALF_UP`
     */
    MathContext.UNLIMITED = new MathContext(0, RoundingMode.HALF_UP);
    /**
     * A `MathContext` object with a precision setting
     * matching the precision of the IEEE 754-2019 decimal32 format, 7 digits, and a
     * rounding mode of {@link RoundingMode.HALF_EVEN |  HALF_EVEN}.
     * Note the exponent range of decimal32 is **not** used for
     * rounding.
     */
    MathContext.DECIMAL32 = new MathContext(7, RoundingMode.HALF_EVEN);
    /**
     * A `MathContext` object with a precision setting
     * matching the precision of the IEEE 754-2019 decimal64 format, 16 digits, and a
     * rounding mode of {@link RoundingMode.HALF_EVEN | HALF_EVEN}.
     * Note the exponent range of decimal64 is **not** used for
     * rounding.
     */
    MathContext.DECIMAL64 = new MathContext(16, RoundingMode.HALF_EVEN);
    /**
     * A `MathContext` object with a precision setting
     * matching the precision of the IEEE 754-2019 decimal128 format, 34 digits, and a
     * rounding mode of {@link RoundingMode.HALF_EVEN | HALF_EVEN}.
     * Note the exponent range of decimal64 is **not** used for
     * rounding.
     */
    MathContext.DECIMAL128 = new MathContext(34, RoundingMode.HALF_EVEN);
    /**
     * [BigInt](https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/BigInt) based BigDecimal
     * implementation. This class is ported from java.math.BigDecimal. The following documentation is adapted from openjdk/jdk
     * repository.
     *
     * Immutable, arbitrary-precision signed decimal numbers.  A
     * `BigDecimal` consists of an arbitrary precision number
     * {@link unscaledValue | unscaled value} and a {@link scale | scale}.
     * If zero or positive, the scale is the number of digits to the right of the decimal
     * point. If negative, the unscaled value of the number is multiplied
     * by ten to the power of the negation of the scale.  The value of the
     * number represented by the `BigDecimal` is therefore
     * <code>(unscaledValue &times; 10<sup>-scale</sup>)</code>.
     *
     * The `BigDecimal` class provides operations for
     * arithmetic, scale manipulation, rounding, comparison, hashing, and
     * format conversion.  The {@link toString} method provides a
     * canonical representation of a `BigDecimal`.
     *
     * The `BigDecimal` class gives its user complete control
     * over rounding behavior.  If no rounding mode is specified and the
     * exact result cannot be represented, a `RangeError`
     * is thrown; otherwise, calculations can be carried out to a chosen
     * precision and rounding mode by supplying an appropriate {@link
     * MathContext} object to the operation.  In either case, eight
     * <em>rounding modes</em> are provided for the control of rounding.
     *
     * When a `MathContext` object is supplied with a precision
     * setting of 0 (for example, {@link MathContext.UNLIMITED}),
     * arithmetic operations are exact, as are the arithmetic methods
     * which take no `MathContext` object. As a corollary of
     * computing the exact result, the rounding mode setting of a `
     * MathContext` object with a precision setting of 0 is not used and
     * thus irrelevant.  In the case of divide, the exact quotient could
     * have an infinitely long decimal expansion; for example, 1 divided
     * by 3.  If the quotient has a non-terminating decimal expansion and
     * the operation is specified to return an exact result, a RangeError
     * is thrown.  Otherwise, the exact result of the
     * division is returned, as done for other operations.
     *
     * When the precision setting is not 0, the rules of `BigDecimal`
     * arithmetic are broadly compatible with selected modes
     * of operation of the arithmetic defined in ANSI X3.274-1996 and ANSI
     * X3.274-1996/AM 1-2000 (section 7.4).  Unlike those standards,
     * `BigDecimal` includes many rounding modes.  Any conflicts
     * between these ANSI standards and the `BigDecimal`
     * specification are resolved in favor of `BigDecimal`.
     *
     * Since the same numerical value can have different
     * representations (with different scales), the rules of arithmetic
     * and rounding must specify both the numerical result and the scale
     * used in the result's representation.
     *
     * The different representations of the same numerical value are
     * called members of the same <i>cohort</i>. The {@link
     * compareTo |  natural order} of `BigDecimal`
     * considers members of the same cohort to be equal to each other. In
     * contrast, the {@link equals | equals} method requires both the
     * numerical value and representation to be the same for equality to
     * hold. The results of methods like {@link scale} and {@link
     * unscaledValue} will differ for numerically equal values with
     * different representations.
     *
     * In general the rounding modes and precision setting determine
     * how operations return results with a limited number of digits when
     * the exact result has more digits (perhaps infinitely many in the
     * case of division and square root) than the number of digits returned.
     *
     * First, the total number of digits to return is specified by the
     * `MathContext`'s `precision` setting; this determines
     * the result's <i>precision</i>.  The digit count starts from the
     * leftmost nonzero digit of the exact result.  The rounding mode
     * determines how any discarded trailing digits affect the returned
     * result.
     *
     * For all arithmetic operators, the operation is carried out as
     * though an exact intermediate result were first calculated and then
     * rounded to the number of digits specified by the precision setting
     * (if necessary), using the selected rounding mode.  If the exact
     * result is not returned, some digit positions of the exact result
     * are discarded.  When rounding increases the magnitude of the
     * returned result, it is possible for a new digit position to be
     * created by a carry propagating to a leading "9" digit.
     * For example, rounding the value 999.9 to three digits rounding up
     * would be numerically equal to one thousand, represented as
     * 100&times;10<sup>1</sup>.  In such cases, the new "1" is
     * the leading digit position of the returned result.
     *
     * For methods and constructors with a `MathContext`
     * parameter, if the result is inexact but the rounding mode is {@link
     * RoundingMode.UNNECESSARY | UNNECESSARY}, a RangeError will be thrown.
     *
     * Besides a logical exact result, each arithmetic operation has a
     * preferred scale for representing a result.  The preferred
     * scale for each operation is listed in the table below.
     *
     * <table class="striped" style="text-align:left">
     * <caption>Preferred Scales for Results of Arithmetic Operations
     * </caption>
     * <thead>
     * <tr><th scope="col">Operation</th><th scope="col">Preferred Scale of Result</th></tr>
     * </thead>
     * <tbody>
     * <tr><th scope="row">Add</th><td>max(addend.scale(), augend.scale())</td>
     * <tr><th scope="row">Subtract</th><td>max(minuend.scale(), subtrahend.scale())</td>
     * <tr><th scope="row">Multiply</th><td>multiplier.scale() + multiplicand.scale()</td>
     * <tr><th scope="row">Divide</th><td>dividend.scale() - divisor.scale()</td>
     * <tr><th scope="row">Square root</th><td>radicand.scale()/2</td>
     * </tbody>
     * </table>
     *
     * These scales are the ones used by the methods which return exact
     * arithmetic results; except that an exact divide may have to use a
     * larger scale since the exact result may have more digits.  For
     * example, `1/32` is `0.03125`.
     *
     * Before rounding, the scale of the logical exact intermediate
     * result is the preferred scale for that operation. If the exact
     * numerical result cannot be represented in `precision`
     * digits, rounding selects the set of digits to return and the scale
     * of the result is reduced from the scale of the intermediate result
     * to the least scale which can represent the `precision`
     * digits actually returned.  If the exact result can be represented
     * with at most `precision` digits, the representation
     * of the result with the scale closest to the preferred scale is
     * returned.  In particular, an exactly representable quotient may be
     * represented in fewer than `precision` digits by removing
     * trailing zeros and decreasing the scale.  For example, rounding to
     * three digits using the {@link RoundingMode.FLOOR | floor}
     * rounding mode, <br>
     *
     * `19/100 = 0.19   // number=19,  scale=2` <br>
     *
     * but<br>
     *
     * `21/110 = 0.190  // number=190, scale=3` <br>
     *
     * Note that for add, subtract, and multiply, the reduction in
     * scale will equal the number of digit positions of the exact result
     * which are discarded. If the rounding causes a carry propagation to
     * create a new high-order digit position, an additional digit of the
     * result is discarded than when no new digit position is created.
     *
     * Other methods may have slightly different rounding semantics.
     * For example, the result of the `pow` method using the
     * {@link pow | specified algorithm} can
     * occasionally differ from the rounded mathematical result by more
     * than one unit in the last place, one <i>{@link ulp}</i>.
     *
     * Two types of operations are provided for manipulating the scale
     * of a `BigDecimal`: scaling/rounding operations and decimal
     * point motion operations.  Scaling/rounding operations ({@link
     * setScale} and {@link round}) return a
     * `BigDecimal` whose value is approximately (or exactly) equal
     * to that of the operand, but whose scale or precision is the
     * specified value; that is, they increase or decrease the precision
     * of the stored number with minimal effect on its value.  Decimal
     * point motion operations ({@link movePointLeft} and
     * {@link movePointRight}) return a
     * `BigDecimal` created from the operand by moving the decimal
     * point a specified distance in the specified direction.
     *
     * As a number, the set of values for the scale is large,
     * but bounded. If the scale of a result would exceed the range of a
     * safe number, either by overflow or underflow, the operation may
     * throw a RangerError.
     *
     * For the sake of brevity and clarity, pseudo-code is used
     * throughout the descriptions of `BigDecimal` methods.  The
     * pseudo-code expression `(i + j)` is shorthand for "a
     * `BigDecimal` whose value is that of the `BigDecimal`
     * `i` added to that of the `BigDecimal`
     * `j`." The pseudo-code expression `(i == j)` is
     * shorthand for "`true` if and only if the
     * `BigDecimal` `i` represents the same value as the
     * `BigDecimal` `j`." Other pseudo-code expressions
     * are interpreted similarly.  Square brackets are used to represent
     * the particular `BigInt` and scale pair defining a
     * `BigDecimal` value; for example [19, 2] is the
     * `BigDecimal` numerically equal to 0.19 having a scale of 2.
     *
     * <h2>Relation to IEEE 754 Decimal Arithmetic</h2>
     *
     * Starting with its 2008 revision, the <cite>IEEE 754 Standard for
     * Floating-point Arithmetic</cite> has covered decimal formats and
     * operations. While there are broad similarities in the decimal
     * arithmetic defined by IEEE 754 and by this class, there are notable
     * differences as well. The fundamental similarity shared by
     * `BigDecimal` and IEEE 754 decimal arithmetic is the conceptual
     * operation of computing the mathematical infinitely precise real
     * number value of an operation and then mapping that real number to a
     * representable decimal floating-point value under a <em>rounding
     * policy</em>. The rounding policy is called a {@link
     * RoundingMode | rounding mode} for `BigDecimal` and called a
     * rounding-direction attribute in IEEE 754-2019. When the exact value
     * is not representable, the rounding policy determines which of the
     * two representable decimal values bracketing the exact value is
     * selected as the computed result. The notion of a <em>preferred
     * scale/preferred exponent</em> is also shared by both systems.
     *
     * For differences, IEEE 754 includes several kinds of values not
     * modeled by `BigDecimal` including negative zero, signed
     * infinities, and NaN (not-a-number). IEEE 754 defines formats, which
     * are parameterized by base (binary or decimal), number of digits of
     * precision, and exponent range. A format determines the set of
     * representable values. Most operations accept as input one or more
     * values of a given format and produce a result in the same format.
     * A `BigDecimal`'s {@link scale} is equivalent to
     * negating an IEEE 754 value's exponent. `BigDecimal` values do
     * not have a format in the same sense; all values have the same
     * possible range of scale/exponent and the {@link
     * unscaledValue | unscaled value} has arbitrary precision. Instead,
     * for the `BigDecimal` operations taking a `MathContext`
     * parameter, if the `MathContext` has a nonzero precision, the
     * set of possible representable values for the result is determined
     * by the precision of the `MathContext` argument. For example
     * in `BigDecimal`, if a nonzero three-digit number and a
     * nonzero four-digit number are multiplied together in the context of
     * a `MathContext` object having a precision of three, the
     * result will have three digits (assuming no overflow or underflow,
     * etc.).
     *
     * The rounding policies implemented by `BigDecimal`
     * operations indicated by {@link RoundingMode | rounding modes}
     * are a proper superset of the IEEE 754 rounding-direction
     * attributes.
     *
     * `BigDecimal` arithmetic will most resemble IEEE 754
     * decimal arithmetic if a `MathContext` corresponding to an
     * IEEE 754 decimal format, such as {@link MathContext.DECIMAL64 |
     * decimal64} or {@link MathContext.DECIMAL128 | decimal128} is
     * used to round all starting values and intermediate operations. The
     * numerical values computed can differ if the exponent range of the
     * IEEE 754 format being approximated is exceeded since a
     * `MathContext` does not constrain the scale of `BigDecimal`
     * results. Operations that would generate a NaN or exact infinity,
     * such as dividing by zero, throw a RangeError in
     * `BigDecimal` arithmetic.
     *
     */
    /**
     * Registered symbol Node.js uses to look up a custom `util.inspect` /
     * `console.log` representation. Harmless in browsers.
     * @internal
     */
    const inspectCustomSymbol = Symbol.for('nodejs.util.inspect.custom');
    class BigDecimal {
        /**
         * Rejects anything that is not a Java `int`.
         *
         * Java types scales, exponents and point shifts as `int`, so a fractional or non-finite
         * value cannot arise there. JavaScript has only `number`, and an unchecked one propagates
         * into scale arithmetic and the string layout, producing malformed output such as `'N.a'`
         * or a `BigDecimal` whose `scale()` is fractional. Validating at each public boundary keeps
         * every such value out of the core.
         * @internal
         */
        static requireInt32(name, value) {
            BigDecimal.requireInteger(name, value);
            if (value > BigDecimal.MAX_INT_VALUE || value < BigDecimal.MIN_INT_VALUE) {
                throw new RangeError(`${name} is out of the 32-bit integer range: ${value}`);
            }
        }
        /**
         * Rejects a non-integral argument, without constraining its magnitude.
         *
         * Only for arguments that carry their own, tighter range check — currently just `pow`'s
         * exponent, which Java limits to ±999999999 well inside the `int` range. Anything typed
         * `int` in Java should use {@link requireInt32} instead.
         *
         * An earlier revision used this for scales and point shifts too, reasoning that an
         * out-of-range *argument* was not itself an error because `checkScale` reproduces Java's
         * behaviour for the resulting scale. That was wrong: `checkScale` models a scale computed
         * internally by adding two valid `int`s, whereas Java's public parameters cannot be out of
         * range in the first place. Admitting one let a caller build a value Java cannot represent
         * — `Big(0).setScale(2147483648).scale()` returned 2147483648, since a zero significand
         * takes any scale without ever reaching the overflow path.
         * @internal
         */
        static requireInteger(name, value) {
            if (!Number.isInteger(value)) {
                throw new RangeError(`${name} must be an integer: ${value}`);
            }
        }
        /**
         * Rejects anything that is not a member of {@link RoundingMode}.
         *
         * A plain `RoundingMode[value]` lookup is not sufficient on its own: it is an index, so
         * `NaN`, `4.5` and `null` all miss every key and previously fell through the switch
         * statements to the default branch, silently behaving as though a valid mode had been
         * supplied. An explicit integer-and-range test is the only form that covers the runtime
         * space a caller can actually reach.
         * @internal
         */
        static requireRoundingMode(value) {
            if (!Number.isInteger(value) || value < RoundingMode.UP || value > RoundingMode.UNNECESSARY) {
                throw new RangeError(`Invalid rounding mode: ${String(value)}`);
            }
        }
        /**
         * Returns a `MathContext` that is safe to read.
         *
         * `MathContext` is validated in its constructor and frozen, but a caller can still reach the
         * arithmetic core with something that never went through it: a structurally compatible object
         * literal, or an instance from a separately compiled bundle. Those carry no guarantee that
         * `precision` is an integer, and a fractional precision makes the digit-stepping reduction
         * loops in `round()`/`sqrt()` spin forever. Anything that is not one of our own frozen
         * instances is therefore rebuilt through the constructor, which re-runs validation.
         * @internal
         */
        static normalizeMathContext(mc) {
            if (mc instanceof MathContext && Object.isFrozen(mc))
                return mc;
            if (mc === null || typeof mc !== 'object') {
                throw new RangeError(`MathContext expected, got: ${String(mc)}`);
            }
            return new MathContext(mc.precision, mc.roundingMode);
        }
        /**
         * Returns 10 to the power n, as a `BigInt`. Results are cached up to
         * n = {@link BIG_TEN_POWERS_TABLE_MAX}; the table grows by doubling.
         * @internal
         */
        static bigTenToThe(n) {
            const table = BigDecimal.BIG_TEN_POWERS_TABLE;
            if (n < table.length)
                return table[n];
            if (n <= BigDecimal.BIG_TEN_POWERS_TABLE_MAX) {
                let newLen = table.length * 2;
                while (newLen <= n)
                    newLen *= 2;
                if (newLen > BigDecimal.BIG_TEN_POWERS_TABLE_MAX + 1)
                    newLen = BigDecimal.BIG_TEN_POWERS_TABLE_MAX + 1;
                for (let i = table.length; i < newLen; i++)
                    table[i] = table[i - 1] * BigDecimal.tenBigInt;
                return table[n];
            }
            return BigDecimal.tenBigInt ** BigInt(n);
        }
        /**
         * Apply a parsed exponent to a running scale.
         *
         * Deliberately unchecked. Java holds `scl` in a `long` for the whole of the string
         * constructor and range-checks it exactly once, at the end, after any MathContext
         * rounding has been applied — see `checkParsedScale`. Rejecting here instead would
         * reject inputs the JDK accepts, because rounding can bring an out-of-range scale
         * back into range.
         *
         * Both operands are small enough that the subtraction is exact in a double: `scl`
         * is bounded by the input length and `parseExp` admits at most 10 exponent digits.
         * @internal
         */
        static adjustScale(scl, exp) {
            return scl - exp;
        }
        /**
         * Final scale check for the string constructor, mirroring Java's
         * `if ((int) scl != scl) throw new NumberFormatException("Exponent overflow.")`.
         *
         * Java stopped rejecting out-of-range *exponents* up front in JDK 19 (JDK-8287376) so
         * that `new BigDecimal(x.toString())` always round-trips: `BigDecimal.valueOf(1, Integer.MIN_VALUE)`
         * prints `1E+2147483648`, whose exponent does not fit an `int` even though the scale
         * it denotes does. What must fit is the resulting scale, and only once it is final.
         * @internal
         */
        static checkParsedScale(scl) {
            if (scl > BigDecimal.MAX_INT_VALUE || scl < BigDecimal.MIN_INT_VALUE) {
                throw new RangeError('Exponent overflow.');
            }
            return scl;
        }
        // #endregion
        // #region Construction, parsing & factories
        /** @internal */
        constructor(bigIntValue, intCompact, scale, precision) {
            this.intVal = bigIntValue;
            this._scale = scale;
            this._precision = precision;
            this.intCompact = intCompact;
        }
        /**
         * Translates a character array representation of a
         * `BigDecimal` into a `BigDecimal`.
         *
         * @param input input string
         * @param offset first character in the string to inspect.
         * @param len number of characters to consider.
         * @param scale scale value
         * @param mc the context to use.
         * @throws RangeError if `input` is not a valid
         * representation of a `BigDecimal` or the defined subarray
         * is not wholly within `input`.
         * @internal
         */
        static fromString(input, offset, len, scale, mc = MathContext.UNLIMITED) {
            // This is the primary string to BigDecimal constructor
            // Use locals for all fields values until completion
            let prec = 0; // record precision value
            let scl = scale || 0; // record scale value
            let rs = 0; // the compact value in long
            let rb = null; // the inflated value in BigInt
            // use array bounds checking to handle too-long, len == 0,
            // bad offset, etc.
            // handle the sign
            let isneg = false; // assume positive
            const first = input.charCodeAt(offset);
            if (first === 45) { // '-'
                isneg = true; // leading minus means negative
                offset++;
                len--;
            }
            else if (first === 43) { // '+' leading + allowed
                offset++;
                len--;
            }
            // should now be at numeric part of the significand
            let dot = false; // true when there is a '.'
            let exp = 0; // exponent
            let c; // current character code
            const isCompact = len <= this.MAX_COMPACT_DIGITS;
            // integer significand array & idx is the index to it. The array
            // is ONLY used when we can't use a compact representation.
            let idx = 0;
            if (isCompact) {
                // First compact case, we need not to preserve the character
                // and we can just compute the value in place.
                for (; len > 0; offset++, len--) {
                    c = input.charCodeAt(offset);
                    if (c === 48) { // '0': have zero
                        if (prec === 0)
                            prec = 1;
                        else if (rs !== 0) {
                            rs *= 10;
                            ++prec;
                        } // else digit is a redundant leading zero
                        if (dot)
                            ++scl;
                    }
                    else if (c >= 49 && c <= 57) { // '1'..'9': have digit
                        const digit = c - 48;
                        if (prec !== 1 || rs !== 0)
                            ++prec; // prec unchanged if preceded by 0s
                        rs = rs * 10 + digit;
                        if (dot)
                            ++scl;
                    }
                    else if (c === 46) { // '.': have dot
                        if (dot) // two dots
                            throw new RangeError('Character array contains more than one decimal point.');
                        dot = true;
                    }
                    else if (c === 101 || c === 69) { // 'e' / 'E'
                        exp = BigDecimal.parseExp(input, offset, len);
                        break; // [saves a test]
                    }
                    else {
                        throw new RangeError('Character ' + input[offset]
                            + ' is neither a decimal digit number, decimal point, nor'
                            + ' "e" notation exponential mark.');
                    }
                }
                if (prec === 0) // no digits found
                    throw new RangeError('No digits found.');
                // Adjust scale if exp is not zero.
                if (exp !== 0) { // had significant exponent
                    scl = BigDecimal.adjustScale(scl, exp);
                }
                rs = isneg ? -rs : rs;
                const mcp = mc.precision;
                let drop = prec - mcp; // prec has range [1, MAX_INT], mcp has range [0, MAX_INT];
                // therefore, this subtract cannot overflow
                if (mcp > 0 && drop > 0) { // do rounding
                    while (drop > 0) {
                        // Unchecked, like Java's `scl -= drop` on a long: the scale is only
                        // required to be in range once rounding has finished (checkParsedScale).
                        scl = scl - drop;
                        rs = BigDecimal.divideAndRound(rs, BigDecimal.TEN_POWERS_TABLE[drop], mc.roundingMode);
                        prec = BigDecimal.integerDigitLength(rs);
                        drop = prec - mcp;
                    }
                }
            }
            else {
                const start = offset; // digits and at most one dot run from here to the exponent mark or end
                let dotPos = -1;
                for (; len > 0; offset++, len--) {
                    c = input.charCodeAt(offset);
                    // have digit
                    if (c >= 48 && c <= 57) {
                        if (c === 48) {
                            if (prec === 0) {
                                prec = 1;
                            }
                            else if (idx !== 0) {
                                idx++;
                                prec++;
                            } // else c must be a redundant leading zero
                        }
                        else {
                            if (prec !== 1 || idx !== 0)
                                prec++; // prec unchanged if preceded by 0s
                            idx++;
                        }
                        if (dot)
                            scl++;
                        continue;
                    }
                    // have dot
                    if (c === 46) {
                        if (dot) { // two dots
                            throw new RangeError('String contains more than one decimal point.');
                        }
                        dot = true;
                        dotPos = offset;
                        continue;
                    }
                    // exponent expected
                    if (c !== 101 && c !== 69) {
                        throw new RangeError('String is missing "e" notation exponential mark.');
                    }
                    exp = BigDecimal.parseExp(input, offset, len);
                    break; // [saves a test]
                }
                // here when no characters left
                if (prec === 0) { // no digits found
                    throw new RangeError('No digits found.');
                }
                // Adjust scale if exp is not zero.
                if (exp !== 0) { // had significant exponent
                    scl = BigDecimal.adjustScale(scl, exp);
                }
                // Slice the digit run out of the input instead of rebuilding it
                // character by character; BigInt tolerates leading zeros.
                const stringValue = dotPos < 0
                    ? input.slice(start, offset)
                    : input.slice(start, dotPos) + input.slice(dotPos + 1, offset);
                if (isneg)
                    rb = BigInt('-' + stringValue);
                else
                    rb = BigInt(stringValue);
                rs = BigDecimal.compactValFor(rb);
                const mcp = mc.precision;
                if (mcp > 0 && (prec > mcp)) {
                    if (rs === BigDecimal.INFLATED) {
                        let drop = prec - mcp;
                        while (drop > 0) {
                            scl = scl - drop; // unchecked; see checkParsedScale
                            rb = BigDecimal.divideAndRoundByTenPow(rb, drop, mc.roundingMode);
                            rs = BigDecimal.compactValFor(rb);
                            if (rs !== BigDecimal.INFLATED) {
                                prec = BigDecimal.integerDigitLength(rs);
                                break;
                            }
                            prec = BigDecimal.bigDigitLength(rb);
                            drop = prec - mcp;
                        }
                    }
                    if (rs !== BigDecimal.INFLATED) {
                        let drop = prec - mcp;
                        while (drop > 0) {
                            scl = scl - drop; // unchecked; see checkParsedScale
                            rs = BigDecimal.divideAndRound(rs, BigDecimal.TEN_POWERS_TABLE[drop], mc.roundingMode);
                            prec = BigDecimal.integerDigitLength(rs);
                            drop = prec - mcp;
                        }
                        rb = null;
                    }
                }
            }
            return new BigDecimal(rb, rs, BigDecimal.checkParsedScale(scl), prec);
        }
        /** @internal */
        static fromBigInt(value, scale, mc) {
            if (scale === undefined) {
                if (mc === undefined) {
                    return BigDecimal.fromBigInt3(value);
                }
                else {
                    return BigDecimal.fromBigInt2(value, 0, mc);
                }
            }
            else {
                if (mc === undefined) {
                    return BigDecimal.fromBigInt4(value, scale);
                }
                else {
                    return BigDecimal.fromBigInt2(value, scale, mc);
                }
            }
        }
        /**
         * Translates a `BigInt` unscaled value and a number
         * scale into a `BigDecimal`, with rounding
         * according to the context settings.  The value of the
         * `BigDecimal` is <code>(unscaledVal &times;
         * 10<sup>-scale</sup>)</code>, rounded according to the
         * `precision` and rounding mode settings.
         *
         * @param intVal unscaled value of the `BigDecimal`.
         * @param scale       scale of the `BigDecimal`.
         * @param mc          the context to use.
         * @internal
         */
        static fromBigInt2(intVal, scale, mc) {
            let unscaledVal = intVal;
            let compactVal = BigDecimal.compactValFor(unscaledVal);
            const mcp = mc.precision;
            let prec = 0;
            if (mcp > 0) { // do rounding
                const mode = mc.roundingMode;
                if (compactVal === BigDecimal.INFLATED) {
                    prec = BigDecimal.bigDigitLength(unscaledVal);
                    let drop = prec - mcp;
                    while (drop > 0) {
                        scale = BigDecimal.checkScaleNonZero(scale - drop);
                        unscaledVal = BigDecimal.divideAndRoundByTenPow(unscaledVal, drop, mode);
                        compactVal = BigDecimal.compactValFor(unscaledVal);
                        if (compactVal !== BigDecimal.INFLATED) {
                            break;
                        }
                        prec = BigDecimal.bigDigitLength(unscaledVal);
                        drop = prec - mcp;
                    }
                }
                if (compactVal !== BigDecimal.INFLATED) {
                    prec = BigDecimal.integerDigitLength(compactVal);
                    let drop = prec - mcp; // drop can't be more than 15
                    while (drop > 0) {
                        scale = BigDecimal.checkScaleNonZero(scale - drop);
                        compactVal = BigDecimal.divideAndRound(compactVal, BigDecimal.TEN_POWERS_TABLE[drop], mode);
                        prec = BigDecimal.integerDigitLength(compactVal);
                        drop = prec - mcp;
                    }
                    unscaledVal = null;
                }
            }
            return new BigDecimal(unscaledVal, compactVal, scale, prec);
        }
        /**
         * Translates a `BigInteger` into a `BigDecimal`.
         * The scale of the `BigDecimal` is zero.
         *
         * @param intVal `BigInt` value to be converted to
         *            `BigDecimal`.
         * @internal
         */
        static fromBigInt3(intVal) {
            const intCompact = BigDecimal.compactValFor(intVal);
            return new BigDecimal(intVal, intCompact, 0, 0);
        }
        /**
         * Translates a `BigInt` unscaled value and a number
         * scale into a `BigDecimal`.  The value of
         * the `BigDecimal` is
         * <code>(unscaledVal &times; 10<sup>-scale</sup>)</code>.
         *
         * @param intVal unscaled value of the `BigDecimal`.
         * @param scale       scale of the `BigDecimal`.
         * @internal
         */
        static fromBigInt4(intVal, scale) {
            // Negative scales are now allowed
            const intCompact = BigDecimal.compactValFor(intVal);
            return new BigDecimal(intVal, intCompact, scale, 0);
        }
        /** @internal */
        static fromBigInt5(intVal, scale, prec) {
            const intCompact = BigDecimal.compactValFor(intVal);
            if (intCompact === 0) {
                return BigDecimal.zeroValueOf(scale);
            }
            else if (scale === 0 && intCompact >= 0 && intCompact < BigDecimal.ZERO_THROUGH_TEN.length) {
                return BigDecimal.ZERO_THROUGH_TEN[intCompact];
            }
            return new BigDecimal(intVal, intCompact, scale, prec);
        }
        /**
         * Translates a `double` into a `BigDecimal`, using
         * the `double`'s canonical string representation provided
         * by the String constructor.
         *
         * @param double `double` to convert to a `BigDecimal`.
         * @param mc math context to use
         * @return a `BigDecimal` whose value is equal to or approximately
         * equal to the value of `double`.
         * @throws RangeError if `double` is not a valid `BigDecimal`
         * @internal
         */
        static fromDouble(double, mc) {
            const strValue = String(double);
            return BigDecimal.fromString(strValue, 0, strValue.length, 0, mc);
        }
        /**
         * Construct a new BigDecimal from a number with given scale and precision
         * @param value integer value
         * @param scale scale value
         * @param mc math context value
         * @internal
         */
        static fromInteger(value, scale, mc) {
            if (mc !== undefined) {
                return BigDecimal.fromNumber5(value, mc);
            }
            else {
                if (scale !== undefined) {
                    return BigDecimal.fromInteger3(value, scale);
                }
                else {
                    return BigDecimal.fromInteger4(value);
                }
            }
        }
        /** @internal */
        static fromInteger2(value, scale, prec) {
            if (scale === 0 && value >= 0 && value < BigDecimal.ZERO_THROUGH_TEN.length) {
                return BigDecimal.ZERO_THROUGH_TEN[value];
            }
            else if (value === 0) {
                return BigDecimal.zeroValueOf(scale);
            }
            return new BigDecimal(value === BigDecimal.INFLATED ? BigDecimal.INFLATED_BIGINT : null, value, scale, prec);
        }
        /**
         * Translates a `number` unscaled value and a `number`
         * scale into a `BigDecimal`.
         *
         * @param value unscaled value of the `BigDecimal`.
         * @param scale       scale of the `BigDecimal`.
         * @return a `BigDecimal` whose value is
         * <code>(unscaledVal &times; 10<sup>-scale</sup>)</code>.
         * @internal
         */
        static fromInteger3(value, scale) {
            if (scale === 0) {
                return BigDecimal.fromInteger4(value);
            }
            else if (value === 0) {
                return BigDecimal.zeroValueOf(scale);
            }
            return new BigDecimal(value === BigDecimal.INFLATED ? BigDecimal.INFLATED_BIGINT : null, value, scale, 0);
        }
        /**
         * Translates an integer value into a `BigDecimal`
         * with a scale of zero.
         *
         * @param value value of the `BigDecimal`.
         * @return a `BigDecimal` whose value is `value`.
         * @internal
         */
        static fromInteger4(value) {
            const cached = this.ZERO_THROUGH_TEN[value];
            if (cached !== undefined) {
                return cached;
            }
            else if (value !== BigDecimal.INFLATED) {
                return new BigDecimal(null, value, 0, 0);
            }
            else {
                return new BigDecimal(this.INFLATED_BIGINT, value, 0, 0);
            }
        }
        /**
         * Translates an integer into a `BigDecimal`, with
         * rounding according to the context settings.  The scale of the
         * `BigDecimal`, before any rounding, is zero.
         *
         * @param value number value to be converted to `BigDecimal`.
         * @param mc  the context to use.
         * @internal
         */
        static fromNumber5(value, mc) {
            // value is never INFLATED here: fromValue routes value <= MIN_SAFE_INTEGER
            // to the string path, so the JDK's Long.MIN_VALUE inflated-rounding branch
            // has no JS equivalent and was removed.
            const mcp = mc.precision;
            let prec = 0;
            let scl = 0;
            if (mcp > 0) { // do rounding
                prec = BigDecimal.integerDigitLength(value);
                let drop = prec - mcp;
                while (drop > 0) {
                    scl = BigDecimal.checkScaleNonZero(scl - drop);
                    value = BigDecimal.divideAndRound(value, BigDecimal.TEN_POWERS_TABLE[drop], mc.roundingMode);
                    prec = BigDecimal.integerDigitLength(value);
                    drop = prec - mcp;
                }
            }
            return new BigDecimal(null, value, scl, prec);
        }
        /**
         * Returns number of digits in a integer
         * @param value integer value
         * @internal
         */
        static integerDigitLength(value) {
            const n = Math.abs(value);
            const table = BigDecimal.TEN_POWERS_TABLE;
            for (let i = 1; i < table.length; i++) {
                if (n < table[i])
                    return i;
            }
            return 16; // callers only pass values up to MAX_SAFE_INTEGER, which has 16 digits
        }
        /**
         * parse exponent
         * @internal
         */
        static parseExp(input, offset, len) {
            let exp = 0;
            offset++;
            let c = input[offset];
            len--;
            const negexp = (c === '-');
            // optional sign
            if (negexp || c === '+') {
                offset++;
                c = input[offset];
                len--;
            }
            if (len <= 0) { // no exponent digits
                throw new RangeError('No exponent digits');
            }
            // skip leading zeros in the exponent
            while (len > 10 && c === '0') {
                offset++;
                c = input[offset];
                len--;
            }
            if (len > 10) { // too many nonzero exponent digits
                throw new RangeError('Too many nonzero exponent digits');
            }
            // c now holds first digit of exponent
            for (;; len--) {
                let v;
                if (c >= '0' && c <= '9') {
                    v = +c;
                }
                else {
                    // not a digit
                    throw new RangeError('Not a digit.');
                }
                exp = exp * 10 + v;
                if (len === 1)
                    break; // that was final character
                offset++;
                c = input[offset];
            }
            if (negexp) // apply sign
                exp = -exp;
            return exp;
        }
        /** @internal */
        static fromValue(value, scale, mc) {
            // Java's scale is an int. Validated here because fromValue is the single entry point for every
            // construction path; a NaN or fractional scale otherwise reaches the string layout and produces
            // malformed output such as '1ENaN'.
            // Unlike the scale-shifting operations, a construction scale has no checkScale overflow
            // path behind it, so the 32-bit range is enforced here directly.
            if (scale !== undefined)
                BigDecimal.requireInt32('Scale', scale);
            if (typeof value === 'number') {
                if (value > Number.MAX_VALUE || value < -Number.MAX_VALUE) {
                    throw new RangeError('Number must be in the range [-Number.MAX_VALUE, Number.MAX_VALUE]');
                }
                if (scale !== undefined && mc !== undefined) {
                    throw new RangeError('When constructing from a number, you cannot give both scale and MathContext.');
                }
                if (!Number.isInteger(value)) {
                    if (scale !== undefined) {
                        throw new RangeError('You should not give scale when number is a double');
                    }
                    return BigDecimal.fromDouble(value, mc);
                }
                if (!(value > Number.MIN_SAFE_INTEGER && value <= Number.MAX_SAFE_INTEGER)) {
                    // Past the safe-integer range the double no longer carries every digit it
                    // prints, so route through the string form rather than BigInt(value): the
                    // string is the shortest decimal that reproduces the double, whereas BigInt
                    // would materialise the exact binary value and hand back digits the caller
                    // never wrote. This mirrors Java's BigDecimal.valueOf(double) over
                    // new BigDecimal(double).
                    value = String(value);
                    return BigDecimal.fromString(value, 0, value.length, scale, mc);
                }
                return BigDecimal.fromInteger(value, scale, mc);
            }
            if (typeof value === 'bigint') {
                return BigDecimal.fromBigInt(value, scale, mc);
            }
            if (value instanceof BigDecimal) {
                if (scale !== undefined) {
                    throw new RangeError('You should give scale only with BigInts or integers');
                }
                if (mc !== undefined) {
                    return value.round(mc); // apply the context, as construction from any other type does
                }
                return new BigDecimal(value.intVal, value.intCompact, value.scale(), value._precision);
            }
            if (scale !== undefined) {
                throw new RangeError('You should give scale only with BigInts or integers');
            }
            value = String(value);
            return BigDecimal.fromString(value, 0, value.length, 0, mc);
        }
        /**
         * Converts a value to BigDecimal if it is not already.
         * @param value
         * @internal
         */
        static convertToBigDecimal(value) {
            if (value instanceof BigDecimal)
                return value;
            return BigDecimal.fromValue(value);
        }
        // #endregion
        // #region Internals: sign, scale checks, rounding & normalization
        /** @internal */
        static add1(fst, scale1, snd, scale2) {
            let rscale = scale1;
            const sdiff = rscale - scale2;
            if (sdiff !== 0) {
                if (sdiff < 0) {
                    const raise = this.checkScale3(fst, -sdiff);
                    rscale = scale2;
                    fst = BigDecimal.bigMultiplyPowerTen3(fst, raise);
                }
                else {
                    const raise = this.checkScale3(snd, sdiff);
                    snd = BigDecimal.bigMultiplyPowerTen3(snd, raise);
                }
            }
            const sum = fst + snd;
            const sameSignum = (fst === BigDecimal.zeroBigInt && snd === BigDecimal.zeroBigInt) ||
                (fst > BigDecimal.zeroBigInt && snd > BigDecimal.zeroBigInt) ||
                (fst < BigDecimal.zeroBigInt && snd < BigDecimal.zeroBigInt);
            return sameSignum ? new BigDecimal(sum, BigDecimal.INFLATED, rscale, 0) : BigDecimal.fromBigInt5(sum, rscale, 0);
        }
        /** @internal */
        static add2(xs, scale1, snd, scale2) {
            let rscale = scale1;
            const sdiff = rscale - scale2;
            const sameSigns = (snd === BigDecimal.zeroBigInt && xs === 0) ||
                (snd > BigDecimal.zeroBigInt && xs > 0) ||
                (snd < BigDecimal.zeroBigInt && xs < 0);
            let sum;
            if (sdiff < 0) {
                const raise = this.checkScale2(xs, -sdiff);
                rscale = scale2;
                const scaledX = BigDecimal.integerMultiplyPowerTen(xs, raise);
                if (scaledX === BigDecimal.INFLATED) {
                    sum = snd + BigDecimal.bigMultiplyPowerTen2(xs, raise);
                }
                else {
                    sum = snd + BigInt(scaledX);
                }
            }
            else { // if (sdiff > 0) {
                const raise = this.checkScale3(snd, sdiff);
                snd = BigDecimal.bigMultiplyPowerTen3(snd, raise);
                sum = snd + BigInt(xs);
            }
            return (sameSigns) ?
                new BigDecimal(sum, BigDecimal.INFLATED, rscale, 0) : BigDecimal.fromBigInt5(sum, rscale, 0);
        }
        /** @internal */
        static add3(xs, scale1, ys, scale2) {
            const sdiff = scale1 - scale2;
            if (sdiff === 0) {
                return BigDecimal.add4(xs, ys, scale1);
            }
            else if (sdiff < 0) {
                const raise = this.checkScale2(xs, -sdiff);
                const scaledX = BigDecimal.integerMultiplyPowerTen(xs, raise);
                if (scaledX !== BigDecimal.INFLATED) {
                    return BigDecimal.add4(scaledX, ys, scale2);
                }
                else {
                    const bigsum = BigDecimal.bigMultiplyPowerTen2(xs, raise) + BigInt(ys);
                    // Same-sign test; Java's (xs ^ ys) >= 0 is invalid here since ^ truncates to int32
                    return ((xs < 0) === (ys < 0)) ?
                        new BigDecimal(bigsum, BigDecimal.INFLATED, scale2, 0) : BigDecimal.fromBigInt5(bigsum, scale2, 0);
                }
            }
            else {
                const raise = this.checkScale2(ys, sdiff);
                const scaledY = BigDecimal.integerMultiplyPowerTen(ys, raise);
                if (scaledY !== BigDecimal.INFLATED) {
                    return BigDecimal.add4(xs, scaledY, scale1);
                }
                else {
                    const bigsum = BigDecimal.bigMultiplyPowerTen2(ys, raise) + BigInt(xs);
                    // Same-sign test; Java's (xs ^ ys) >= 0 is invalid here since ^ truncates to int32
                    return ((xs < 0) === (ys < 0)) ?
                        new BigDecimal(bigsum, BigDecimal.INFLATED, scale1, 0) : BigDecimal.fromBigInt5(bigsum, scale1, 0);
                }
            }
        }
        /** @internal */
        static add4(xs, ys, scale) {
            const sum = BigDecimal.add5(xs, ys);
            if (sum !== BigDecimal.INFLATED)
                return BigDecimal.fromInteger3(sum, scale);
            return BigDecimal.fromBigInt5(BigInt(xs) + BigInt(ys), scale, 0);
        }
        /**
         * returns INFLATED if overflows
         * @internal
         */
        static add5(xs, ys) {
            const sum = xs + ys;
            // Guard both directions: beyond ±(2^53-1) the float sum may be off by one,
            // and sums at/below MIN_SAFE_INTEGER would collide with the INFLATED sentinel.
            if (sum >= Number.MAX_SAFE_INTEGER || sum <= Number.MIN_SAFE_INTEGER)
                return BigDecimal.INFLATED;
            return sum;
        }
        /**
         * Compute val * 10 ^ n; return this product if it is
         * representable as a long, INFLATED otherwise.
         * @internal
         */
        static integerMultiplyPowerTen(val, n) {
            if (val === 0 || n <= 0)
                return val;
            const tab = BigDecimal.TEN_POWERS_TABLE;
            const bounds = BigDecimal.THRESHOLDS_TABLE;
            if (n < tab.length && n < bounds.length) {
                const tenpower = tab[n];
                if (val === 1)
                    return tenpower;
                if (Math.abs(val) <= bounds[n])
                    return val * tenpower;
            }
            return BigDecimal.INFLATED;
        }
        /**
         * Returns the signum function of this `BigDecimal`.
         *
         * @return -1, 0, or 1 as the value of this `BigDecimal`
         *         is negative, zero, or positive.
         */
        signum() {
            // Compact is the common case; only touch the BigInt path when inflated
            // so we don't do a wasted BigInt comparison on every call (hot path for
            // abs/compareTo/add).
            if (this.intCompact !== BigDecimal.INFLATED) {
                return this.intCompact > 0 ? 1 : (this.intCompact < 0 ? -1 : 0);
            }
            return BigDecimal.bigIntSignum(this.intVal);
        }
        /**
         * Checks whether this `BigDecimal` is zero.
         *
         * @return true if the value of this `BigDecimal` is zero, false otherwise.
         */
        isZero() {
            return this.signum() === 0;
        }
        /**
         * Checks whether this `BigDecimal` is positive.
         *
         * @return true if the value of this `BigDecimal` is greater than zero, false otherwise.
         */
        isPositive() {
            return this.signum() > 0;
        }
        /**
         * Checks whether this `BigDecimal` is negative.
         *
         * @return true if the value of this `BigDecimal` is less than zero, false otherwise.
         */
        isNegative() {
            return this.signum() < 0;
        }
        /**
         * Returns unscaled value of this `BigDecimal` as `BigInt`
         * @internal
         */
        inflated() {
            return this.intVal === null ? BigInt(this.intCompact) : this.intVal;
        }
        /**
         * Returns the compact value for given `BigInt`, or
         * INFLATED if too big. Relies on internal representation of
         * `BigInt`.
         * @internal
         */
        static compactValFor(value) {
            if (value > Number.MAX_SAFE_INTEGER || value < Number.MIN_SAFE_INTEGER) {
                return BigDecimal.INFLATED;
            }
            return Number(value);
        }
        /** @internal */
        checkScale(val) {
            if (val > BigDecimal.MAX_INT_VALUE || val < BigDecimal.MIN_INT_VALUE) {
                val = val > BigDecimal.MAX_INT_VALUE ? BigDecimal.MAX_INT_VALUE : BigDecimal.MIN_INT_VALUE;
                if (this.intCompact !== 0 && (this.intVal === null || BigDecimal.bigIntSignum(this.intVal) !== 0))
                    throw new RangeError(val > 0 ? 'Scale too high' : 'Scale too less');
            }
            return val;
        }
        /** @internal */
        static checkScale2(intCompact, val) {
            if (val > BigDecimal.MAX_INT_VALUE || val < BigDecimal.MIN_INT_VALUE) {
                val = (val > BigDecimal.MAX_INT_VALUE) ? BigDecimal.MAX_INT_VALUE : BigDecimal.MIN_INT_VALUE;
                if (intCompact !== 0) {
                    throw new RangeError(val > 0 ? 'Scale too high' : 'Scale too less');
                }
            }
            return val;
        }
        /** @internal */
        static checkScale3(intVal, val) {
            if (val > BigDecimal.MAX_INT_VALUE || val < BigDecimal.MIN_INT_VALUE) {
                val = (val > BigDecimal.MAX_INT_VALUE) ? BigDecimal.MAX_INT_VALUE : BigDecimal.MIN_INT_VALUE;
                if (intVal !== BigDecimal.zeroBigInt) {
                    throw new RangeError(val > 0 ? 'Scale too high' : 'Scale too less');
                }
            }
            return val;
        }
        /**
         * the same as checkScale where value!=0
         * @internal
         */
        static checkScaleNonZero(val) {
            if (val > BigDecimal.MAX_INT_VALUE || val < BigDecimal.MIN_INT_VALUE) {
                throw new RangeError(val > 0 ? 'Scale too high' : 'Scale too less');
            }
            return val;
        }
        /**
         * Divides `BigInt` value by ten power.
         * @internal
         */
        static divideAndRoundByTenPow(intVal, tenPow, roundingMode) {
            if (tenPow < BigDecimal.TEN_POWERS_TABLE.length)
                intVal = BigDecimal.divideAndRound5(intVal, tenPow, roundingMode);
            else
                intVal = BigDecimal.divideAndRound6(intVal, BigDecimal.bigTenToThe(tenPow), roundingMode);
            return intVal;
        }
        /**
         * Divides `number by `number and do rounding based on the
         * passed in roundingMode.
         * @internal
         */
        static divideAndRound(ldividend, ldivisor, roundingMode) {
            const q = Math.trunc(ldividend / ldivisor);
            if (roundingMode === RoundingMode.DOWN)
                return q;
            const r = ldividend % ldivisor;
            const qsign = ((ldividend < 0) === (ldivisor < 0)) ? 1 : -1;
            if (r !== 0) {
                const increment = BigDecimal.needIncrement(ldivisor, roundingMode, qsign, q, r);
                return increment ? q + qsign : q;
            }
            else {
                return q;
            }
        }
        /**
         * Compute this * 10 ^ n.
         * Needed mainly to allow special casing to trap zero value
         * @internal
         */
        bigMultiplyPowerTen(n) {
            if (n <= 0)
                return this.inflated();
            return this.inflated() * BigDecimal.bigTenToThe(n);
        }
        /** @internal */
        static bigMultiplyPowerTen2(value, n) {
            if (n <= 0)
                return BigInt(value);
            return BigDecimal.bigTenToThe(n) * BigInt(value);
        }
        /** @internal */
        static bigMultiplyPowerTen3(value, n) {
            if (n <= 0)
                return value;
            return BigDecimal.bigTenToThe(n) * value;
        }
        /** @internal */
        static zeroValueOf(scale) {
            if (scale >= 0 && scale < BigDecimal.ZERO_SCALED_BY.length)
                return BigDecimal.ZERO_SCALED_BY[scale];
            else
                return new BigDecimal(BigDecimal.zeroBigInt, 0, scale, 1);
        }
        precision() {
            let result = this._precision;
            if (result === 0) {
                const s = this.intCompact;
                if (s !== BigDecimal.INFLATED)
                    result = BigDecimal.integerDigitLength(s);
                else
                    result = BigDecimal.bigDigitLength(this.intVal);
                this._precision = result;
            }
            return result;
        }
        /**
         * Returns a `BigDecimal` rounded according to the MathContext
         * settings;
         * If rounding is needed a new `BigDecimal` is created and returned.
         *
         * @param val the value to be rounded
         * @param mc  the context to use.
         * @return a `BigDecimal` rounded according to the MathContext
         * settings.  May return `value`, if no rounding needed.
         * @throws RangeError if the rounding mode is
         *                             `RoundingMode.UNNECESSARY` and the
         *                             result is inexact.
         * @internal
         */
        static doRound(val, mc) {
            const mcp = mc.precision;
            let wasDivided = false;
            if (mcp > 0) {
                let intVal = val.intVal;
                let compactVal = val.intCompact;
                let scale = val._scale;
                let prec = val.precision();
                const mode = mc.roundingMode;
                let drop;
                if (compactVal === BigDecimal.INFLATED) {
                    drop = prec - mcp;
                    while (drop > 0) {
                        scale = BigDecimal.checkScaleNonZero(scale - drop);
                        intVal = BigDecimal.divideAndRoundByTenPow(intVal, drop, mode);
                        wasDivided = true;
                        compactVal = BigDecimal.compactValFor(intVal);
                        if (compactVal !== BigDecimal.INFLATED) {
                            prec = BigDecimal.integerDigitLength(compactVal);
                            break;
                        }
                        // Dropping `drop` digits from a prec-digit value leaves exactly
                        // mcp digits, or mcp+1 when a rounding carry reached 10^mcp.
                        prec = BigDecimal.bigIntCompareMagnitude(intVal, BigDecimal.bigTenToThe(mcp)) >= 0 ?
                            mcp + 1 : mcp;
                        drop = prec - mcp;
                    }
                }
                if (compactVal !== BigDecimal.INFLATED) {
                    drop = prec - mcp; // drop can't be more than 15
                    while (drop > 0) {
                        scale = BigDecimal.checkScaleNonZero(scale - drop);
                        compactVal = BigDecimal.divideAndRound(compactVal, BigDecimal.TEN_POWERS_TABLE[drop], mc.roundingMode);
                        wasDivided = true;
                        prec = BigDecimal.integerDigitLength(compactVal);
                        drop = prec - mcp;
                        intVal = null;
                    }
                }
                return wasDivided ? new BigDecimal(intVal, compactVal, scale, prec) : val;
            }
            return val;
        }
        /**
         * Returns the number of decimal digits of a bigint, without converting it
         * to a decimal string. The bit length is derived from the hexadecimal
         * string (linear-time, unlike decimal conversion), the digit count is
         * estimated via log10(2) and corrected with at most a couple of bigint
         * comparisons against cached powers of ten.
         * @internal
         */
        static bigDigitLength(b) {
            if (b < BigDecimal.zeroBigInt)
                b = -b;
            if (b < BigDecimal.tenBigInt)
                return 1;
            let d;
            const approx = Number(b);
            if (approx !== Infinity) {
                // Fits a double (< 2^1024, ~308 digits): the rounded conversion is
                // within one digit and costs no allocation.
                d = Math.floor(Math.log10(approx)) + 1;
            }
            else {
                const hex = b.toString(16);
                const bitLength = (hex.length - 1) * 4 + (32 - Math.clz32(parseInt(hex.charAt(0), 16)));
                // 2^(bitLength-1) <= b < 2^bitLength, so the true digit count is d or d+1
                d = Math.floor((bitLength - 1) * BigDecimal.LOG10_2) + 1;
            }
            while (b >= BigDecimal.bigTenToThe(d))
                d++;
            while (b < BigDecimal.bigTenToThe(d - 1))
                d--;
            return d;
        }
        /**
         * Returns a `BigDecimal` created from `BigInt` value with
         * given scale rounded according to the MathContext settings
         * @internal
         */
        static doRound2(intVal, scale, mc) {
            const mcp = mc.precision;
            let prec = 0;
            if (mcp > 0) {
                let compactVal = BigDecimal.compactValFor(intVal);
                const mode = mc.roundingMode;
                let drop;
                if (compactVal === BigDecimal.INFLATED) {
                    prec = BigDecimal.bigDigitLength(intVal);
                    drop = prec - mcp;
                    while (drop > 0) {
                        scale = BigDecimal.checkScaleNonZero(scale - drop);
                        intVal = BigDecimal.divideAndRoundByTenPow(intVal, drop, mode);
                        compactVal = BigDecimal.compactValFor(intVal);
                        if (compactVal !== BigDecimal.INFLATED) {
                            break;
                        }
                        // Dropping `drop` digits from a prec-digit value leaves exactly
                        // mcp digits, or mcp+1 when a rounding carry reached 10^mcp.
                        prec = BigDecimal.bigIntCompareMagnitude(intVal, BigDecimal.bigTenToThe(mcp)) >= 0 ?
                            mcp + 1 : mcp;
                        drop = prec - mcp;
                    }
                }
                if (compactVal !== BigDecimal.INFLATED) {
                    prec = BigDecimal.integerDigitLength(compactVal);
                    drop = prec - mcp; // drop can't be more than 18
                    while (drop > 0) {
                        scale = BigDecimal.checkScaleNonZero(scale - drop);
                        compactVal = BigDecimal.divideAndRound(compactVal, BigDecimal.TEN_POWERS_TABLE[drop], mc.roundingMode);
                        prec = BigDecimal.integerDigitLength(compactVal);
                        drop = prec - mcp;
                    }
                    return BigDecimal.fromInteger2(compactVal, scale, prec);
                }
            }
            return new BigDecimal(intVal, BigDecimal.INFLATED, scale, prec);
        }
        /**
         * Returns a `BigDecimal` created from `number` value with
         * given scale rounded according to the MathContext settings
         * @internal
         */
        static doRound3(compactVal, scale, mc) {
            const mcp = mc.precision;
            if (mcp > 0 && mcp < 16) {
                let prec = BigDecimal.integerDigitLength(compactVal);
                let drop = prec - mcp; // drop can't be more than 15
                while (drop > 0) {
                    scale = BigDecimal.checkScaleNonZero(scale - drop);
                    compactVal = BigDecimal.divideAndRound(compactVal, BigDecimal.TEN_POWERS_TABLE[drop], mc.roundingMode);
                    prec = BigDecimal.integerDigitLength(compactVal);
                    drop = prec - mcp;
                }
                return BigDecimal.fromInteger2(compactVal, scale, prec);
            }
            return BigDecimal.fromInteger3(compactVal, scale);
        }
        /** @internal */
        static stripZerosToMatchScale(intVal, intCompact, scale, preferredScale) {
            if (intCompact !== BigDecimal.INFLATED) {
                return BigDecimal.createAndStripZerosToMatchScale(intCompact, scale, preferredScale);
            }
            else {
                return BigDecimal.createAndStripZerosToMatchScale2(intVal === null ? BigDecimal.INFLATED_BIGINT : intVal, scale, preferredScale);
            }
        }
        /**
         * Remove insignificant trailing zeros from this
         * value until the preferred scale is reached or no
         * more zeros can be removed. If the preferred scale is less than
         * BigDecimal.MIN_INT_VALUE, all the trailing zeros will be removed.
         *
         * @return new `BigDecimal` with a scale possibly reduced
         * to be closed to the preferred scale.
         * @throws RangeError if scale overflows.
         * @internal
         */
        static createAndStripZerosToMatchScale(compactVal, scale, preferredScale) {
            while (Math.abs(compactVal) >= 10 && scale > preferredScale) {
                if ((compactVal & 1) !== 0)
                    break;
                const r = compactVal % 10;
                if (r !== 0)
                    break;
                compactVal /= 10;
                scale = this.checkScale2(compactVal, scale - 1);
            }
            return BigDecimal.fromInteger3(compactVal, scale);
        }
        /**
         * Remove insignificant trailing zeros from this
         * bigint value until the preferred scale is reached or no
         * more zeros can be removed. If the preferred scale is less than
         * BigDecimal.MIN_INT_VALUE, all the trailing zeros will be removed.
         *
         * @return new `BigDecimal` with a scale possibly reduced
         * to be closed to the preferred scale.
         * @throws RangeError if scale overflows.
         * @internal
         */
        static createAndStripZerosToMatchScale2(intVal, scale, preferredScale) {
            // Strip trailing zeros in chunks of up to 15 digits instead of one
            // bigint division per digit. Every decimal zero contributes a factor of
            // two, so the binary trailing-zero count of the low bits — an O(1)
            // probe, no bigint division — bounds how many digits can possibly be
            // stripped; the common no-zeros case exits on it for free.
            if (intVal !== BigDecimal.zeroBigInt) {
                while (scale > preferredScale) {
                    const low32 = Number(BigInt.asUintN(32, intVal));
                    const maxByTwos = low32 === 0 ? 15 : 31 - Math.clz32(low32 & -low32);
                    if (maxByTwos === 0) // odd => no trailing zero
                        break;
                    const k = Math.min(maxByTwos, 15, scale - preferredScale);
                    let r = Math.abs(Number(intVal % BigDecimal.bigTenToThe(k)));
                    let tz; // trailing zeros in the low k-digit chunk
                    if (r === 0) {
                        tz = k;
                    }
                    else {
                        tz = 0;
                        while (r % 10 === 0) {
                            r /= 10;
                            tz++;
                        }
                    }
                    if (tz === 0)
                        break;
                    if (scale - tz < BigDecimal.MIN_INT_VALUE)
                        throw new RangeError('Scale too less');
                    intVal = intVal / BigDecimal.bigTenToThe(tz);
                    scale -= tz;
                    if (tz < 15) // a nonzero digit or the factor-of-two bound ends the run
                        break;
                }
            }
            return BigDecimal.fromBigInt5(intVal, scale, 0);
        }
        /**
         * Match the scales of two `BigDecimal`s to align their
         * least significant digits.
         *
         * If the scales of val[0] and val[1] differ, rescale
         * (non-destructively) the lower-scaled `BigDecimal` so
         * they match.  That is, the lower-scaled reference will be
         * replaced by a reference to a new object with the same scale as
         * the other `BigDecimal`.
         *
         * @param val array of two elements referring to the two
         *            `BigDecimal`s to be aligned.
         * @internal
         */
        static matchScale(val) {
            if (val[0]._scale < val[1]._scale) {
                val[0] = val[0].setScale(val[1]._scale, RoundingMode.UNNECESSARY);
            }
            else if (val[1]._scale < val[0]._scale) {
                val[1] = val[1].setScale(val[0]._scale, RoundingMode.UNNECESSARY);
            }
        }
        /**
         * Returns an array of length two, the sum of whose entries is
         * equal to the rounded sum of the `BigDecimal` arguments.
         *
         * If the digit positions of the arguments have a sufficient
         * gap between them, the value smaller in magnitude can be
         * condensed into a "sticky bit" and the end result will
         * round the same way <em>if</em> the precision of the final
         * result does not include the high order digit of the small
         * magnitude operand.
         *
         * Note that while strictly speaking this is an optimization,
         * it makes a much wider range of additions practical.
         *
         * This corresponds to a pre-shift operation in a fixed
         * precision floating-point adder; this method is complicated by
         * variable precision of the result as determined by the
         * MathContext.  A more nuanced operation could implement a
         * "right shift" on the smaller magnitude operand so
         * that the number of digits of the smaller operand could be
         * reduced even though the significands partially overlapped.
         * @internal
         */
        preAlign(augend, padding, mc) {
            let big;
            let small;
            if (padding < 0) {
                big = this;
                small = augend;
            }
            else {
                big = augend;
                small = this;
            }
            const estResultUlpScale = big._scale - big.precision() + mc.precision;
            const smallHighDigitPos = small._scale - small.precision() + 1;
            if (smallHighDigitPos > big._scale + 2 &&
                smallHighDigitPos > estResultUlpScale + 2) {
                small = BigDecimal.fromInteger3(small.signum(), this.checkScale(Math.max(big._scale, estResultUlpScale) + 3));
            }
            return [big, small];
        }
        // #endregion
        // #region Arithmetic: negate, add, subtract, multiply, divide
        /**
         * Returns a `BigDecimal` whose value is `(-this)`,
         * with rounding according to the context settings.
         *
         * @param mc the context to use.
         * @return `-this`, rounded as necessary.
         */
        negate(mc) {
            if (mc !== undefined)
                mc = BigDecimal.normalizeMathContext(mc);
            let result = this.intCompact === BigDecimal.INFLATED ?
                new BigDecimal(-this.intVal, BigDecimal.INFLATED, this._scale, this._precision) :
                BigDecimal.fromInteger2(-this.intCompact, this._scale, this._precision);
            if (mc) {
                result = result.plus(mc);
            }
            return result;
        }
        /**
         * Returns a `BigDecimal` whose value is `(this + augend)`,
         * with rounding according to the context settings.
         *
         * If either number is zero and the precision setting is nonzero then
         * the other number, rounded if necessary, is used as the result.
         *
         * @param augend value to be added to this `BigDecimal`. This value will
         * be converted to a `BigDecimal` before the operation.
         * See the {@link Big | constructor} to learn more about the conversion.
         * @param mc the context to use.
         * @return `this + augend`, rounded as necessary.
         * @example
         * ```ts
         * Big('0.1').add('0.2').toString(); // '0.3'
         * Big('1.0').add('2.00').toString(); // '3.00' (scale is the max of the two)
         * ```
         */
        add(augend, mc) {
            if (mc !== undefined)
                mc = BigDecimal.normalizeMathContext(mc);
            augend = BigDecimal.convertToBigDecimal(augend);
            if (!mc || (mc && mc.precision === 0)) {
                if (this.intCompact !== BigDecimal.INFLATED) {
                    if (augend.intCompact !== BigDecimal.INFLATED) {
                        return BigDecimal.add3(this.intCompact, this._scale, augend.intCompact, augend._scale);
                    }
                    else {
                        return BigDecimal.add2(this.intCompact, this._scale, augend.intVal, augend._scale);
                    }
                }
                else {
                    if (augend.intCompact !== BigDecimal.INFLATED) {
                        return BigDecimal.add2(augend.intCompact, augend._scale, this.intVal, this._scale);
                    }
                    else {
                        return BigDecimal.add1(this.intVal, this._scale, augend.intVal, augend._scale);
                    }
                }
            }
            // If either number is zero then the other number, rounded and
            // scaled if necessary, is used as the result.
            let lhs = this;
            const lhsIsZero = lhs.signum() === 0;
            const augendIsZero = augend.signum() === 0;
            if (lhsIsZero || augendIsZero) {
                const preferredScale = Math.max(lhs._scale, augend._scale);
                if (lhsIsZero && augendIsZero)
                    return BigDecimal.zeroValueOf(preferredScale);
                const result = lhsIsZero ? BigDecimal.doRound(augend, mc) : BigDecimal.doRound(lhs, mc);
                if (result._scale === preferredScale)
                    return result;
                else if (result._scale > preferredScale) {
                    return BigDecimal.stripZerosToMatchScale(result.intVal, result.intCompact, result._scale, preferredScale);
                }
                else { // result.scale < preferredScale
                    const precisionDiff = mc.precision - result.precision();
                    const scaleDiff = preferredScale - result._scale;
                    if (precisionDiff >= scaleDiff)
                        return result.setScale(preferredScale); // can achieve target scale
                    else
                        return result.setScale(result._scale + precisionDiff);
                }
            }
            const padding = lhs._scale - augend._scale;
            if (padding !== 0) { // scales differ; alignment needed
                const arg = this.preAlign(augend, padding, mc);
                BigDecimal.matchScale(arg);
                lhs = arg[0];
                augend = arg[1];
            }
            return BigDecimal.doRound2(lhs.inflated() + augend.inflated(), lhs._scale, mc);
        }
        /**
         * Returns a `BigDecimal` whose value is `(this - subtrahend)`,
         * with rounding according to the context settings.
         *
         * If `subtrahend` is zero then this, rounded if necessary, is used as the
         * result.  If this is zero then the result is `subtrahend.negate(mc)`.
         *
         * @param subtrahend value to be subtracted from this `BigDecimal`. This value
         * will be converted to a `BigDecimal` before the operation.
         * See the {@link Big | constructor} to learn more about the conversion.
         * @param mc the context to use.
         * @return `this - subtrahend`, rounded as necessary.
         * @example
         * ```ts
         * Big('0.3').subtract('0.1').toString(); // '0.2'
         * ```
         */
        subtract(subtrahend, mc) {
            if (mc !== undefined)
                mc = BigDecimal.normalizeMathContext(mc);
            subtrahend = BigDecimal.convertToBigDecimal(subtrahend);
            if (!mc || (mc && mc.precision === 0)) {
                if (this.intCompact !== BigDecimal.INFLATED) {
                    if ((subtrahend.intCompact !== BigDecimal.INFLATED)) {
                        return BigDecimal.add3(this.intCompact, this._scale, -subtrahend.intCompact, subtrahend._scale);
                    }
                    else {
                        return BigDecimal.add2(this.intCompact, this._scale, -subtrahend.intVal, subtrahend._scale);
                    }
                }
                else {
                    if ((subtrahend.intCompact !== BigDecimal.INFLATED)) {
                        // Pair of subtrahend values given before pair of
                        // values from this BigDecimal to avoid need for
                        // method overloading on the specialized add method
                        return BigDecimal.add2(-subtrahend.intCompact, subtrahend._scale, this.intVal, this._scale);
                    }
                    else {
                        return BigDecimal.add1(this.intVal, this._scale, -subtrahend.intVal, subtrahend._scale);
                    }
                }
            }
            // share the special rounding code in add()
            return this.add(subtrahend.negate(), mc);
        }
        /**
         * Returns a `BigDecimal` whose value is <code>(this &times;
         * multiplicand)</code>, with rounding according to the context settings.
         *
         * @param multiplicand value to be multiplied by this `BigDecimal`. This
         * value will be converted to a `BigDecimal` before the operation.
         * See the {@link Big | constructor} to learn more about the conversion.
         * @param mc the context to use.
         * @return `this * multiplicand`, rounded as necessary.
         * @example
         * ```ts
         * Big('19.99').multiply(3).toString(); // '59.97'
         * Big('1.5').multiply('1.5').toString(); // '2.25' (scale is the sum of the two)
         * ```
         */
        multiply(multiplicand, mc) {
            if (mc !== undefined)
                mc = BigDecimal.normalizeMathContext(mc);
            multiplicand = BigDecimal.convertToBigDecimal(multiplicand);
            if (!mc || (mc && mc.precision === 0)) {
                const productScale = this.checkScale(this._scale + multiplicand._scale);
                if (this.intCompact !== BigDecimal.INFLATED) {
                    if ((multiplicand.intCompact !== BigDecimal.INFLATED)) {
                        return BigDecimal.multiply2(this.intCompact, multiplicand.intCompact, productScale);
                    }
                    else {
                        return BigDecimal.multiply3(this.intCompact, multiplicand.intVal, productScale);
                    }
                }
                else {
                    if ((multiplicand.intCompact !== BigDecimal.INFLATED)) {
                        return BigDecimal.multiply3(multiplicand.intCompact, this.intVal, productScale);
                    }
                    else {
                        return BigDecimal.multiply4(this.intVal, multiplicand.intVal, productScale);
                    }
                }
            }
            const productScale = this.checkScale(this._scale + multiplicand._scale);
            if (this.intCompact !== BigDecimal.INFLATED) {
                if ((multiplicand.intCompact !== BigDecimal.INFLATED)) {
                    return BigDecimal.multiplyAndRound1(this.intCompact, multiplicand.intCompact, productScale, mc);
                }
                else {
                    return BigDecimal.multiplyAndRound2(this.intCompact, multiplicand.intVal, productScale, mc);
                }
            }
            else {
                if ((multiplicand.intCompact !== BigDecimal.INFLATED)) {
                    return BigDecimal.multiplyAndRound2(multiplicand.intCompact, this.intVal, productScale, mc);
                }
                else {
                    return BigDecimal.multiplyAndRound3(this.intVal, multiplicand.intVal, productScale, mc);
                }
            }
        }
        /**
         * Returns a `BigDecimal` whose value is `(this / divisor)`,
         * and whose scale is as specified.  If rounding must
         * be performed to generate a result with the specified scale, the
         * specified rounding mode is applied.
         *
         * @param divisor value by which this `BigDecimal` is to be divided.
         * This value will be converted to a `BigDecimal` before the operation.
         * See the {@link Big | constructor} to learn more about the conversion.
         * @param scale scale of the `BigDecimal` quotient to be returned.
         * @param roundingMode rounding mode to apply.
         * @return `this / divisor`
         * @throws RangeError
         * * If `divisor` is zero
         * * If `roundingMode==RoundingMode.UNNECESSARY` and the specified scale is insufficient to represent the result
         *   of the division exactly.
         * * If scale is given but rounding mode is not given.
         * @example
         * ```ts
         * Big('1').divide('4').toString(); // '0.25' — exact, terminates
         * Big('1').divide('3', 5, RoundingMode.HALF_UP).toString(); // '0.33333'
         * Big('1').divide('3'); // throws RangeError — non-terminating, no scale given
         * ```
         */
        divide(divisor, scale, roundingMode) {
            if (scale !== undefined)
                BigDecimal.requireInt32('Scale', scale);
            if (roundingMode !== undefined)
                BigDecimal.requireRoundingMode(roundingMode);
            divisor = BigDecimal.convertToBigDecimal(divisor);
            /*
             * Handle zero cases first.
             */
            if (divisor.signum() === 0) {
                if (this.signum() === 0)
                    throw new RangeError('Division undefined');
                throw new RangeError('Division by zero');
            }
            if (roundingMode === undefined) {
                if (scale !== undefined) {
                    throw new RangeError('Rounding mode is necessary if scale is given.');
                }
                else {
                    return this.divide6(divisor);
                }
            }
            else {
                if (scale === undefined) {
                    scale = this._scale;
                }
                if (roundingMode < RoundingMode.UP || roundingMode > RoundingMode.UNNECESSARY)
                    throw new RangeError('Invalid rounding mode');
                // A zero dividend is exactly zero at the requested scale, whatever the divisor and
                // rounding mode. Java arrives at the same value through the general path, which
                // materialises 10^scale to rescale a zero significand — about 1.2s at scale 1e7 on
                // JDK 26. This returns the identical result (verified against the JDK across
                // positive, negative and defaulted scales, and UNNECESSARY) without building it.
                // It is a shortcut for a degenerate input, not a bound on the work a large scale
                // can ask for: a nonzero dividend at the same scale genuinely has that many digits.
                if (this.signum() === 0)
                    return BigDecimal.zeroValueOf(scale);
                if (this.intCompact !== BigDecimal.INFLATED) {
                    if ((divisor.intCompact !== BigDecimal.INFLATED)) {
                        return BigDecimal.divide7(this.intCompact, this._scale, divisor.intCompact, divisor._scale, scale, roundingMode);
                    }
                    else {
                        return BigDecimal.divide8(this.intCompact, this._scale, divisor.intVal, divisor._scale, scale, roundingMode);
                    }
                }
                else {
                    if ((divisor.intCompact !== BigDecimal.INFLATED)) {
                        return BigDecimal.divide9(this.intVal, this._scale, divisor.intCompact, divisor._scale, scale, roundingMode);
                    }
                    else {
                        return BigDecimal.divide10(this.intVal, this._scale, divisor.intVal, divisor._scale, scale, roundingMode);
                    }
                }
            }
        }
        /** @internal */
        static saturateScale(scale) {
            if (scale <= BigDecimal.MAX_INT_VALUE && scale >= BigDecimal.MIN_INT_VALUE) {
                return scale;
            }
            else {
                return (scale < 0 ? BigDecimal.MIN_INT_VALUE : BigDecimal.MAX_INT_VALUE);
            }
        }
        /** @internal */
        divide6(divisor) {
            // Calculate preferred scale
            const preferredScale = BigDecimal.saturateScale(this._scale - divisor._scale);
            if (this.signum() === 0) // 0/y
                return BigDecimal.zeroValueOf(preferredScale);
            else {
                /*
                 * If the quotient this/divisor has a terminating decimal
                 * expansion, the expansion can have no more than
                 * (a.precision() + ceil(10*b.precision)/3) digits.
                 * Therefore, create a MathContext object with this
                 * precision and do a divide with the UNNECESSARY rounding
                 * mode.
                 */
                const mc = new MathContext(Math.min(this.precision() + Math.ceil(10.0 * divisor.precision() / 3.0), BigDecimal.MAX_INT_VALUE), RoundingMode.UNNECESSARY);
                let quotient;
                try {
                    quotient = this.divideWithMathContext(divisor, mc);
                }
                catch {
                    throw new RangeError('Non-terminating decimal expansion; ' +
                        'no exact representable decimal result.');
                }
                const quotientScale = quotient.scale();
                // divide(BigDecimal, mc) tries to adjust the quotient to
                // the desired one by removing trailing zeros; since the
                // exact divide method does not have an explicit digit
                // limit, we can add zeros too.
                if (preferredScale > quotientScale)
                    return quotient.setScale(preferredScale, RoundingMode.UNNECESSARY);
                return quotient;
            }
        }
        /**
         * Returns a `BigDecimal` whose value is `(this /
         * divisor)`, with rounding according to the context settings.
         *
         * @param divisor value by which this `BigDecimal` is to be divided.
         * This value will be converted to a `BigDecimal` before the operation.
         * See the {@link Big | constructor} to learn more about the conversion.
         * @param mc the context to use.
         * @throws RangeError if the exact quotient does not have a
         *         terminating decimal expansion, including dividing by zero
         * @return `this / divisor`
         * @example
         * ```ts
         * Big('1').divideWithMathContext('3', MC(5)).toString(); // '0.33333'
         * Big('1').divideWithMathContext('3', MC(5, RoundingMode.UP)).toString(); // '0.33334'
         * ```
         */
        divideWithMathContext(divisor, mc) {
            if (mc !== undefined)
                mc = BigDecimal.normalizeMathContext(mc);
            divisor = BigDecimal.convertToBigDecimal(divisor);
            if (divisor.signum() === 0) { // x/0
                if (this.signum() === 0) // 0/0
                    throw new RangeError('Division undefined'); // NaN
                throw new RangeError('Division by zero');
            }
            if (!mc || (mc && mc.precision === 0)) {
                const preferredScale = BigDecimal.saturateScale(this._scale - divisor._scale);
                if (this.signum() === 0)
                    return BigDecimal.zeroValueOf(preferredScale);
                else {
                    const mc = new MathContext(Math.min(this.precision() + Math.ceil(10.0 * divisor.precision() / 3.0), Number.MAX_SAFE_INTEGER), RoundingMode.UNNECESSARY);
                    let quotient;
                    try {
                        quotient = this.divideWithMathContext(divisor, mc);
                    }
                    catch {
                        throw new RangeError('Non-terminating decimal expansion; no exact representable decimal result.');
                    }
                    const quotientScale = quotient._scale;
                    if (preferredScale > quotientScale)
                        return quotient.setScale(preferredScale, RoundingMode.UNNECESSARY);
                    return quotient;
                }
            }
            const preferredScale = this._scale - divisor._scale;
            // Now calculate the answer.  We use the existing
            // divide-and-round method, but as this rounds to scale we have
            // to normalize the values here to achieve the desired result.
            // For x/y we first handle y=0 and x=0, and then normalize x and
            // y to give x' and y' with the following constraints:
            //   (a) 0.1 <= x' < 1
            //   (b)  x' <= y' < 10*x'
            // Dividing x'/y' with the required scale set to mc.precision then
            // will give a result in the range 0.1 to 1 rounded to exactly
            // the right number of digits (except in the case of a result of
            // 1.000... which can arise when x=y, or when rounding overflows
            // The 1.000... case will reduce properly to 1.
            if (this.signum() === 0)
                return BigDecimal.zeroValueOf(BigDecimal.saturateScale(preferredScale));
            const xscale = this.precision();
            const yscale = divisor.precision();
            if (this.intCompact !== BigDecimal.INFLATED) {
                if (divisor.intCompact !== BigDecimal.INFLATED) {
                    return BigDecimal.divide2(this.intCompact, xscale, divisor.intCompact, yscale, preferredScale, mc);
                }
                else {
                    return BigDecimal.divide3(this.intCompact, xscale, divisor.intVal, yscale, preferredScale, mc);
                }
            }
            else {
                if (divisor.intCompact !== BigDecimal.INFLATED) {
                    return BigDecimal.divide4(this.intVal, xscale, divisor.intCompact, yscale, preferredScale, mc);
                }
                else {
                    return BigDecimal.divide5(this.intVal, xscale, divisor.intVal, yscale, preferredScale, mc);
                }
            }
        }
        /** @internal */
        static multiply1(x, y) {
            const product = x * y;
            if (product <= Number.MAX_SAFE_INTEGER && product > Number.MIN_SAFE_INTEGER) {
                return product;
            }
            return BigDecimal.INFLATED;
        }
        /** @internal */
        static multiply2(x, y, scale) {
            const product = BigDecimal.multiply1(x, y);
            if (product !== BigDecimal.INFLATED) {
                return BigDecimal.fromInteger3(product, scale);
            }
            return new BigDecimal(BigInt(x) * BigInt(y), BigDecimal.INFLATED, scale, 0);
        }
        /** @internal */
        static multiply3(x, y, scale) {
            if (x === 0) {
                return BigDecimal.zeroValueOf(scale);
            }
            return new BigDecimal(y * BigInt(x), BigDecimal.INFLATED, scale, 0);
        }
        /** @internal */
        static multiply4(x, y, scale) {
            return new BigDecimal(x * y, BigDecimal.INFLATED, scale, 0);
        }
        /**
         * Multiplies two integers and rounds according to `MathContext`
         * @internal
         */
        static multiplyAndRound1(x, y, scale, mc) {
            const product = BigDecimal.multiply1(x, y);
            if (product !== BigDecimal.INFLATED) {
                return BigDecimal.doRound3(product, scale, mc);
            }
            let rsign = 1;
            if (x < 0) {
                x = -x;
                rsign = -1;
            }
            if (y < 0) {
                y = -y;
                rsign *= -1;
            }
            const res = new BigDecimal(BigInt(x) * BigInt(y) * BigInt(rsign), BigDecimal.INFLATED, scale, 0);
            return BigDecimal.doRound(res, mc);
        }
        /** @internal */
        static multiplyAndRound2(x, y, scale, mc) {
            if (x === 0) {
                return BigDecimal.zeroValueOf(scale);
            }
            return BigDecimal.doRound2(y * BigInt(x), scale, mc);
        }
        /** @internal */
        static multiplyAndRound3(x, y, scale, mc) {
            return BigDecimal.doRound2(x * y, scale, mc);
        }
        /** @internal */
        static divide2(xs, xscale, ys, yscale, preferredScale, mc) {
            const mcp = mc.precision;
            if (xscale <= yscale && yscale < 15 && mcp < 15) {
                return BigDecimal.divideSmallFastPath(xs, xscale, ys, yscale, preferredScale, mc);
            }
            if (BigDecimal.compareMagnitudeNormalized(xs, xscale, ys, yscale) > 0) { // satisfy constraint (b)
                yscale -= 1; // [that is, divisor *= 10]
            }
            const roundingMode = mc.roundingMode;
            // In order to find out whether the divide generates the exact result,
            // we avoid calling the above divide method. 'quotient' holds the
            // return BigDecimal object whose scale will be set to 'scl'.
            const scl = BigDecimal.checkScaleNonZero(preferredScale + yscale - xscale + mcp);
            let quotient;
            if (BigDecimal.checkScaleNonZero(mcp + yscale - xscale) > 0) {
                const raise = BigDecimal.checkScaleNonZero(mcp + yscale - xscale);
                let scaledXs;
                if ((scaledXs = BigDecimal.integerMultiplyPowerTen(xs, raise)) === BigDecimal.INFLATED) {
                    const rb = BigDecimal.bigMultiplyPowerTen2(xs, raise);
                    quotient = BigDecimal.divideAndRound4(rb, ys, scl, roundingMode, BigDecimal.checkScaleNonZero(preferredScale));
                }
                else {
                    quotient = BigDecimal.divideAndRound2(scaledXs, ys, scl, roundingMode, BigDecimal.checkScaleNonZero(preferredScale));
                }
            }
            else {
                const newScale = BigDecimal.checkScaleNonZero(xscale - mcp);
                if (newScale === yscale) { // easy case
                    quotient = BigDecimal.divideAndRound2(xs, ys, scl, roundingMode, BigDecimal.checkScaleNonZero(preferredScale));
                }
                else {
                    const raise = BigDecimal.checkScaleNonZero(newScale - yscale);
                    let scaledYs;
                    if ((scaledYs = BigDecimal.integerMultiplyPowerTen(ys, raise)) === BigDecimal.INFLATED) {
                        const rb = BigDecimal.bigMultiplyPowerTen2(ys, raise);
                        quotient = BigDecimal.divideAndRound3(BigInt(xs), rb, scl, roundingMode, BigDecimal.checkScaleNonZero(preferredScale));
                    }
                    else {
                        quotient = BigDecimal.divideAndRound2(xs, scaledYs, scl, roundingMode, BigDecimal.checkScaleNonZero(preferredScale));
                    }
                }
            }
            // doRound, here, only affects 1000000000 case.
            return BigDecimal.doRound(quotient, mc);
        }
        /** @internal */
        static divide3(xs, xscale, ys, yscale, preferredScale, mc) {
            // Normalize dividend & divisor so that both fall into [0.1, 0.999...]
            if (BigDecimal.compareMagnitudeNormalized2(xs, xscale, ys, yscale) > 0) { // satisfy constraint (b)
                yscale -= 1; // [that is, divisor *= 10]
            }
            const mcp = mc.precision;
            const roundingMode = mc.roundingMode;
            // In order to find out whether the divide generates the exact result,
            // we avoid calling the above divide method. 'quotient' holds the
            // return BigDecimal object whose scale will be set to 'scl'.
            let quotient;
            const scl = BigDecimal.checkScaleNonZero(preferredScale + yscale - xscale + mcp);
            if (BigDecimal.checkScaleNonZero(mcp + yscale - xscale) > 0) {
                const raise = BigDecimal.checkScaleNonZero(mcp + yscale - xscale);
                const rb = BigDecimal.bigMultiplyPowerTen2(xs, raise);
                quotient = BigDecimal.divideAndRound3(rb, ys, scl, roundingMode, BigDecimal.checkScaleNonZero(preferredScale));
            }
            else {
                const newScale = BigDecimal.checkScaleNonZero(xscale - mcp);
                const raise = BigDecimal.checkScaleNonZero(newScale - yscale);
                const rb = BigDecimal.bigMultiplyPowerTen3(ys, raise);
                quotient = BigDecimal.divideAndRound3(BigInt(xs), rb, scl, roundingMode, BigDecimal.checkScaleNonZero(preferredScale));
            }
            // doRound, here, only affects 1000000000 case.
            return BigDecimal.doRound(quotient, mc);
        }
        /** @internal */
        static divide4(xs, xscale, ys, yscale, preferredScale, mc) {
            // Normalize dividend & divisor so that both fall into [0.1, 0.999...]
            if ((-BigDecimal.compareMagnitudeNormalized2(ys, yscale, xs, xscale)) > 0) { // satisfy constraint (b)
                yscale -= 1; // [that is, divisor *= 10]
            }
            const mcp = mc.precision;
            const roundingMode = mc.roundingMode;
            // In order to find out whether the divide generates the exact result,
            // we avoid calling the above divide method. 'quotient' holds the
            // return BigDecimal object whose scale will be set to 'scl'.
            let quotient;
            const scl = BigDecimal.checkScaleNonZero(preferredScale + yscale - xscale + mcp);
            if (BigDecimal.checkScaleNonZero(mcp + yscale - xscale) > 0) {
                const raise = BigDecimal.checkScaleNonZero(mcp + yscale - xscale);
                const rb = BigDecimal.bigMultiplyPowerTen3(xs, raise);
                quotient = BigDecimal.divideAndRound4(rb, ys, scl, roundingMode, BigDecimal.checkScaleNonZero(preferredScale));
            }
            else {
                const newScale = BigDecimal.checkScaleNonZero(xscale - mcp);
                if (newScale === yscale) { // easy case
                    quotient = BigDecimal.divideAndRound4(xs, ys, scl, roundingMode, BigDecimal.checkScaleNonZero(preferredScale));
                }
                else {
                    const raise = BigDecimal.checkScaleNonZero(newScale - yscale);
                    let scaledYs;
                    if ((scaledYs = BigDecimal.integerMultiplyPowerTen(ys, raise)) === BigDecimal.INFLATED) {
                        const rb = BigDecimal.bigMultiplyPowerTen2(ys, raise);
                        quotient = BigDecimal.divideAndRound3(xs, rb, scl, roundingMode, BigDecimal.checkScaleNonZero(preferredScale));
                    }
                    else {
                        quotient = BigDecimal.divideAndRound4(xs, scaledYs, scl, roundingMode, BigDecimal.checkScaleNonZero(preferredScale));
                    }
                }
            }
            // doRound, here, only affects 1000000000 case.
            return BigDecimal.doRound(quotient, mc);
        }
        /** @internal */
        static divide5(xs, xscale, ys, yscale, preferredScale, mc) {
            // Normalize dividend & divisor so that both fall into [0.1, 0.999...]
            if (BigDecimal.compareMagnitudeNormalized3(xs, xscale, ys, yscale) > 0) { // satisfy constraint (b)
                yscale -= 1; // [that is, divisor *= 10]
            }
            const mcp = mc.precision;
            const roundingMode = mc.roundingMode;
            // In order to find out whether the divide generates the exact result,
            // we avoid calling the above divide method. 'quotient' holds the
            // return BigDecimal object whose scale will be set to 'scl'.
            let quotient;
            const scl = BigDecimal.checkScaleNonZero(preferredScale + yscale - xscale + mcp);
            if (BigDecimal.checkScaleNonZero(mcp + yscale - xscale) > 0) {
                const raise = BigDecimal.checkScaleNonZero(mcp + yscale - xscale);
                const rb = BigDecimal.bigMultiplyPowerTen3(xs, raise);
                quotient = BigDecimal.divideAndRound3(rb, ys, scl, roundingMode, BigDecimal.checkScaleNonZero(preferredScale));
            }
            else {
                const newScale = BigDecimal.checkScaleNonZero(xscale - mcp);
                const raise = BigDecimal.checkScaleNonZero(newScale - yscale);
                const rb = BigDecimal.bigMultiplyPowerTen3(ys, raise);
                quotient = BigDecimal.divideAndRound3(xs, rb, scl, roundingMode, BigDecimal.checkScaleNonZero(preferredScale));
            }
            // doRound, here, only affects 1000000000 case.
            return BigDecimal.doRound(quotient, mc);
        }
        // #endregion
        // #region Integer division, remainder & equality
        /**
         * Returns a `BigDecimal` whose value is the integer part
         * of `(this / divisor)`.  Since the integer part of the
         * exact quotient does not depend on the rounding mode, the
         * rounding mode does not affect the values returned by this
         * method.  The preferred scale of the result is
         * `(this.scale() - divisor.scale())`. A
         * `RangeError` is thrown if the integer part of
         * the exact quotient needs more than `mc.precision`
         * digits.
         *
         * @param divisor value by which this `BigDecimal` is to be divided.
         * This value will be converted to a `BigDecimal` before the operation.
         * See the {@link Big | constructor} to learn more about the conversion.
         * @param mc the context to use.
         * @return The integer part of `this / divisor`.
         * @throws RangeError if divisor is 0
         * @throws RangeError if `mc.precision > 0` and the result
         *         requires a precision of more than `mc.precision` digits.
         */
        divideToIntegralValue(divisor, mc) {
            if (mc !== undefined)
                mc = BigDecimal.normalizeMathContext(mc);
            divisor = BigDecimal.convertToBigDecimal(divisor);
            if (!mc || (mc && (mc.precision === 0 || this.compareMagnitude(divisor) < 0))) {
                // Calculate preferred scale
                const preferredScale = BigDecimal.saturateScale(this._scale - divisor._scale);
                if (this.compareMagnitude(divisor) < 0) {
                    // much faster when this << divisor
                    return BigDecimal.zeroValueOf(preferredScale);
                }
                if (this.signum() === 0 && divisor.signum() !== 0)
                    return this.setScale(preferredScale, RoundingMode.UNNECESSARY);
                if (divisor.signum() === 0)
                    throw new RangeError('Division by zero');
                // The integer part of the quotient does not depend on rounding, so
                // compute it directly: align the significands to a common scale and
                // divide with native truncating division.
                const raise = divisor._scale - this._scale;
                let quotient = null;
                const xs = this.intCompact;
                const ys = divisor.intCompact;
                if (xs !== BigDecimal.INFLATED && ys !== BigDecimal.INFLATED) {
                    // Compact path: Math.trunc(a / b) is exact for safe-integer operands.
                    const scaledX = raise >= 0 ? BigDecimal.integerMultiplyPowerTen(xs, raise) : xs;
                    const scaledY = raise >= 0 ? ys : BigDecimal.integerMultiplyPowerTen(ys, -raise);
                    if (scaledX !== BigDecimal.INFLATED && scaledY !== BigDecimal.INFLATED) {
                        quotient = BigDecimal.createAndStripZerosToMatchScale(Math.trunc(scaledX / scaledY), 0, preferredScale);
                    }
                }
                if (quotient === null) {
                    const q = raise >= 0 ?
                        this.bigMultiplyPowerTen(raise) / divisor.inflated() :
                        this.inflated() / divisor.bigMultiplyPowerTen(-raise);
                    const compactQ = BigDecimal.compactValFor(q);
                    quotient = compactQ !== BigDecimal.INFLATED ?
                        BigDecimal.createAndStripZerosToMatchScale(compactQ, 0, preferredScale) :
                        BigDecimal.createAndStripZerosToMatchScale2(q, 0, preferredScale);
                }
                if (quotient._scale < preferredScale) {
                    // pad with zeros if necessary
                    quotient = quotient.setScale(preferredScale, RoundingMode.UNNECESSARY);
                }
                return quotient;
            }
            // Calculate preferred scale
            const preferredScale = BigDecimal.saturateScale(this._scale - divisor._scale);
            /*
             * Perform a normal divide to mc.precision digits.  If the
             * remainder has absolute value less than the divisor, the
             * integer portion of the quotient fits into mc.precision
             * digits.  Next, remove any fractional digits from the
             * quotient and adjust the scale to the preferred value.
             */
            let result = this.divideWithMathContext(divisor, new MathContext(mc.precision, RoundingMode.DOWN));
            if (result._scale < 0) {
                /*
                 * Result is an integer. See if quotient represents the
                 * full integer portion of the exact quotient; if it does,
                 * the computed remainder will be less than the divisor.
                 */
                const product = result.multiply(divisor);
                // If the quotient is the full integer value,
                // |dividend-product| < |divisor|.
                if (this.subtract(product).compareMagnitude(divisor) >= 0) {
                    throw new RangeError('Division impossible');
                }
            }
            else if (result._scale > 0) {
                /*
                 * Integer portion of quotient will fit into precision
                 * digits; recompute quotient to scale 0 to avoid double
                 * rounding and then try to adjust, if necessary.
                 */
                result = result.setScale(0, RoundingMode.DOWN);
            }
            // else result.scale() == 0;
            let precisionDiff;
            if ((preferredScale > result._scale) &&
                (precisionDiff = mc.precision - result.precision()) > 0) {
                return result.setScale(result._scale + Math.min(precisionDiff, preferredScale - result._scale));
            }
            else {
                return BigDecimal.stripZerosToMatchScale(result.intVal, result.intCompact, result._scale, preferredScale);
            }
        }
        /**
         * Returns a `BigDecimal` whose value is `(this % divisor)`, with rounding according to the context settings.
         * The `MathContext` settings affect the implicit divide
         * used to compute the remainder.  The remainder computation
         * itself is by definition exact.  Therefore, the remainder may
         * contain more than `mc.getPrecision()` digits.
         *
         * The remainder is given by
         * `this.subtract(this.divideToIntegralValue(divisor,
         * mc).multiply(divisor))`.  Note that this is not the modulo
         * operation (the result can be negative).
         *
         * @param divisor value by which this `BigDecimal` is to be divided.
         * This value will be converted to a `BigDecimal` before the operation.
         * See the {@link Big | constructor} to learn more about the conversion.
         * @param mc the context to use.
         * @return `this % divisor`, rounded as necessary.
         * @throws RangeError if divisor is 0
         * @throws RangeError if the result is inexact but the
         *         rounding mode is `UNNECESSARY`, or `mc.precision`
         *         > 0 and the result of `this.divideToIntegralValue(divisor)` would
         *         require a precision of more than `mc.precision` digits.
         * @see    {@link divideToIntegralValue}
         */
        remainder(divisor, mc) {
            if (mc !== undefined)
                mc = BigDecimal.normalizeMathContext(mc);
            return this.divideAndRemainder(divisor, mc)[1];
        }
        /**
         * Version of compareTo that ignores sign.
         * @internal
         */
        compareMagnitude(val) {
            // Match scales, avoid unnecessary inflation
            let ys = val.intCompact;
            let xs = this.intCompact;
            if (xs === 0)
                return (ys === 0) ? 0 : -1;
            if (ys === 0)
                return 1;
            const sdiff = this._scale - val._scale;
            if (sdiff !== 0) {
                // Avoid matching scales if the (adjusted) exponents differ
                const xae = this.precision() - this._scale; // [-1]
                const yae = val.precision() - val._scale; // [-1]
                if (xae < yae)
                    return -1;
                if (xae > yae)
                    return 1;
                if (sdiff < 0) {
                    // The cases sdiff <= BigDecimal.MIN_INT_VALUE intentionally fall through.
                    if (sdiff > Number.MIN_SAFE_INTEGER &&
                        (xs === BigDecimal.INFLATED ||
                            (xs = BigDecimal.integerMultiplyPowerTen(xs, -sdiff)) === BigDecimal.INFLATED) &&
                        ys === BigDecimal.INFLATED) {
                        const rb = this.bigMultiplyPowerTen(-sdiff);
                        return BigDecimal.bigIntCompareMagnitude(rb, val.intVal);
                    }
                }
                else { // sdiff > 0
                    // The cases sdiff > Integer.MAX_INT_VALUE intentionally fall through.
                    if (sdiff <= Number.MAX_SAFE_INTEGER &&
                        (ys === BigDecimal.INFLATED ||
                            (ys = BigDecimal.integerMultiplyPowerTen(ys, sdiff)) === BigDecimal.INFLATED) &&
                        xs === BigDecimal.INFLATED) {
                        const rb = val.bigMultiplyPowerTen(sdiff);
                        return BigDecimal.bigIntCompareMagnitude(this.intVal, rb);
                    }
                }
            }
            if (xs !== BigDecimal.INFLATED)
                return (ys !== BigDecimal.INFLATED) ? BigDecimal.integerCompareMagnitude(xs, ys)
                    : -BigDecimal.inflatedCompareMagnitude(val.intVal, xs);
            else if (ys !== BigDecimal.INFLATED)
                return BigDecimal.inflatedCompareMagnitude(this.intVal, ys);
            else
                return BigDecimal.bigIntCompareMagnitude(this.intVal, val.intVal);
        }
        /**
         * Magnitude of an inflated significand vs a compact one. Inflated magnitude is
         * always >= MAX_SAFE_INTEGER >= |compact|, but unlike Java's Long.MIN_VALUE the
         * JS sentinel value ±MAX_SAFE_INTEGER is reachable on both sides, so equality is
         * possible. `intVal` is null when the inflated side is a scaling-overflow marker,
         * which is strictly larger in magnitude.
         * @internal
         */
        static inflatedCompareMagnitude(intVal, compact) {
            if (intVal !== null && Math.abs(compact) === Number.MAX_SAFE_INTEGER &&
                BigDecimal.bigIntCompareMagnitude(intVal, BigInt(compact)) === 0) {
                return 0;
            }
            return 1;
        }
        /**
         * Compares this `BigDecimal` with the specified
         * object for equality.  Unlike {@link compareTo},
         * this method considers two `BigDecimal`
         * objects equal only if they are equal in value and
         * scale. Therefore 2.0 is not equal to 2.00 when compared by this
         * method since the former has [`BigInt`, `scale`]
         * components equal to [20, 1] while the latter has components
         * equal to [200, 2].
         *
         * One example that shows how 2.0 and 2.00 are **not**
         * substitutable for each other under some arithmetic operations
         * are the two expressions:
         *
         * ```
         * Big("2.0" ).divide(Big(3), undefined, HALF_UP) // which evaluates to 0.7
         *
         * Big("2.00").divide(Big(3), undefined, HALF_UP) // which evaluates to 0.67.
         *```
         *
         * @param value to which this `BigDecimal` is
         *         to be compared.
         * @return true if and only if the specified value is a
         *         BigDecimal whose value and scale are equal to this
         *         BigDecimal's.
         * @see    {@link compareTo}
         */
        equals(value) {
            if (!(value instanceof BigDecimal)) {
                // A BigDecimal produced by a different build of this library (the CJS and ESM bundles are
                // compiled separately, so they have distinct class identities) fails instanceof even when
                // the values are identical. Fall back to comparing canonical string form, which is injective
                // over (unscaled value, scale) and therefore matches Java's equals semantics exactly.
                // Deliberately does not read internal fields: a foreign instance may come from a different
                // version whose representation differs.
                if (value !== null && typeof value === 'object') {
                    const foreign = value;
                    if (foreign[BigDecimal.BRAND] === true) {
                        return this.toString() === foreign.toString();
                    }
                }
                return false;
            }
            if (value === this)
                return true;
            if (this._scale !== value._scale)
                return false;
            const s = this.intCompact;
            let xs = value.intCompact;
            if (s !== BigDecimal.INFLATED) {
                if (xs === BigDecimal.INFLATED)
                    xs = BigDecimal.compactValFor(value.intVal);
                return xs === s;
            }
            else if (xs !== BigDecimal.INFLATED)
                return xs === BigDecimal.compactValFor(this.intVal);
            return this.inflated() === value.inflated();
        }
        /**
         * Returns a two-element `BigDecimal` array containing the
         * result of `divideToIntegralValue` followed by the result of
         * `remainder` on the two operands calculated with rounding
         * according to the context settings.
         *
         * Note that if both the quotient and remainder are
         * needed, this method is faster than using the
         * `divideToIntegralValue` and `remainder` methods
         * separately because the division need only be carried out once.
         *
         * @param divisor value by which this `BigDecimal` is to be divided,
         *         and the remainder computed. This value will be converted to a
         *         `BigDecimal` before the operation. See the
         *         {@link Big | constructor} to learn more about the conversion.
         * @param mc the context to use.
         * @return a two element `BigDecimal` array: the quotient
         *         (the result of `divideToIntegralValue`) is the
         *         initial element and the remainder is the final element.
         * @throws RangeError if divisor is 0
         * @throws RangeError if the result is inexact but the
         *         rounding mode is `UNNECESSARY`, or `mc.precision > 0`
         *         and the result of `this.divideToIntegralValue(divisor)` would
         *         require a precision of more than `mc.precision` digits.
         * @see    {@link divideToIntegralValue}
         * @see    {@link remainder}
         */
        divideAndRemainder(divisor, mc) {
            if (mc !== undefined)
                mc = BigDecimal.normalizeMathContext(mc);
            divisor = BigDecimal.convertToBigDecimal(divisor);
            const result = new Array(2);
            result[0] = this.divideToIntegralValue(divisor, mc);
            result[1] = this.subtract(result[0].multiply(divisor));
            return result;
        }
        // #endregion
        // #region sqrt, ulp, strip & scale queries
        /**
         * Returns an approximation to the square root of `this`
         * with rounding according to the context settings.
         *
         * The preferred scale of the returned result is equal to
         * `this.scale()/2`. The value of the returned result is
         * always within one ulp of the exact decimal value for the
         * precision in question.  If the rounding mode is
         *  {@link RoundingMode.HALF_UP}, {@link RoundingMode.HALF_DOWN},
         * or {@link RoundingMode.HALF_EVEN}, the
         * result is within one half an ulp of the exact decimal value.
         *
         * @param mc the context to use.
         * @return the square root of `this`.
         * @throws RangeError if `this` is less than zero.
         * @throws RangeError if an exact result is requested
         * mc.getPrecision() is 0 and there is no finite decimal
         * expansion of the exact result
         * @throws RangeError if mc.getRoundingMode() is `RoundingMode.UNNECESSARY` and
         * the exact result cannot fit in `mc.getPrecision()`
         * digits.
         */
        sqrt(mc) {
            mc = BigDecimal.normalizeMathContext(mc);
            const signum = this.signum();
            if (signum !== 1) {
                let result = null;
                switch (signum) {
                    case -1:
                        throw new RangeError('Attempted square root of negative BigDecimal');
                    case 0:
                        result = BigDecimal.fromInteger3(0, Math.trunc(this._scale / 2));
                        return result;
                    default:
                        throw new RangeError('Bad value from signum');
                }
            }
            else {
                /*
                 * The following code draws on the algorithm presented in
                 * "Properly Rounded Variable Precision Square Root," Hull and
                 * Abrham, ACM Transactions on Mathematical Software, Vol 11,
                 * No. 3, September 1985, Pages 229-237.
                 *
                 * The BigDecimal computational model differs from the one
                 * presented in the paper in several ways: first BigDecimal
                 * numbers aren't necessarily normalized, second many more
                 * rounding modes are supported, including UNNECESSARY, and
                 * exact results can be requested.
                 *
                 * The main steps of the algorithm below are as follows,
                 * first argument reduce the value to the numerical range
                 * [1, 10) using the following relations:
                 *
                 * x = y * 10 ^ exp
                 * sqrt(x) = sqrt(y) * 10^(exp / 2) if exp is even
                 * sqrt(x) = sqrt(y/10) * 10 ^((exp+1)/2) is exp is odd
                 *
                 * Then use Newton's iteration on the reduced value to compute
                 * the numerical digits of the desired result.
                 *
                 * Finally, scale back to the desired exponent range and
                 * perform any adjustment to get the preferred scale in the
                 * representation.
                 */
                // The code below favors relative simplicity over checking
                // for special cases that could run faster.
                // JDK 26: preferred scale is Math.ceilDiv(scale, 2) (was truncating
                // scale/2 pre-26; e.g. sqrt(4.0) is now 2.0, not 2). Math.ceil(scale/2)
                // is exact for int32 scales and equals ceilDiv for a positive divisor.
                const preferredScale = Math.ceil(this._scale / 2);
                const zeroWithFinalPreferredScale = BigDecimal.fromInteger3(0, preferredScale);
                // First phase of numerical normalization, strip trailing
                // zeros and check for even powers of 10.
                const stripped = this.stripTrailingZeros();
                const strippedScale = stripped._scale;
                // Numerically sqrt(10^2N) = 10^N
                if (stripped.isPowerOfTen() && strippedScale % 2 === 0) {
                    let result = BigDecimal.fromInteger3(1, Math.trunc(strippedScale / 2));
                    if (result._scale !== preferredScale) {
                        // Adjust to requested precision and preferred
                        // scale as appropriate.
                        result = result.add(zeroWithFinalPreferredScale, mc);
                    }
                    return result;
                }
                // After stripTrailingZeros, the representation is normalized as
                //
                // unscaledValue * 10^(-scale)
                //
                // where unscaledValue is an integer with the mimimum
                // precision for the cohort of the numerical value. To
                // allow binary floating-point hardware to be used to get
                // approximately a 15 digit approximation to the square
                // root, it is helpful to instead normalize this so that
                // the significand portion is to right of the decimal
                // point by roughly (scale() - precision() + 1).
                // Now the precision / scale adjustment
                let scaleAdjust;
                const scale = stripped._scale - stripped.precision() + 1;
                if (scale % 2 === 0) {
                    scaleAdjust = scale;
                }
                else {
                    scaleAdjust = scale - 1;
                }
                const working = stripped.scaleByPowerOfTen(scaleAdjust);
                // Use good ole' Math.sqrt to get the initial guess for
                // the Newton iteration, good to at least 15 decimal
                // digits. This approach does incur the cost of a
                //
                // BigDecimal -> double -> BigDecimal
                //
                // conversion cycle, but it avoids the need for several
                // Newton iterations in BigDecimal arithmetic to get the
                // working answer to 15 digits of precision. If many fewer
                // than 15 digits were needed, it might be faster to do
                // the loop entirely in BigDecimal arithmetic.
                //
                // (A double value might have as many as 17 decimal
                // digits of precision; it depends on the relative density
                // of binary and decimal numbers at different regions of
                // the number line.)
                //
                // (It would be possible to check for certain special
                // cases to avoid doing any Newton iterations. For
                // example, if the BigDecimal -> double conversion was
                // known to be exact and the rounding mode had a
                // low-enough precision, the post-Newton rounding logic
                // could be applied directly.)
                const guess = BigDecimal.fromValue(Math.sqrt(working.numberValue()));
                let guessPrecision = 15;
                const originalPrecision = mc.precision;
                let targetPrecision;
                // If an exact value is requested, it must only need about
                // half of the input digits to represent since multiplying
                // an N digit number by itself yield a 2N-1 digit or 2N
                // digit result.
                if (originalPrecision === 0) {
                    targetPrecision = Math.trunc(stripped.precision() / 2) + 1;
                }
                else {
                    /*
                     * To avoid the need for post-Newton fix-up logic, in
                     * the case of half-way rounding modes, double the
                     * target precision so that the "2p + 2" property can
                     * be relied on to accomplish the final rounding.
                     */
                    switch (mc.roundingMode) {
                        case RoundingMode.HALF_UP:
                        case RoundingMode.HALF_DOWN:
                        case RoundingMode.HALF_EVEN:
                            targetPrecision = 2 * originalPrecision;
                            if (targetPrecision < 0)
                                targetPrecision = Number.MAX_SAFE_INTEGER - 2;
                            break;
                        default:
                            targetPrecision = originalPrecision;
                            break;
                    }
                }
                // When setting the precision to use inside the Newton
                // iteration loop, take care to avoid the case where the
                // precision of the input exceeds the requested precision
                // and rounding the input value too soon.
                let approx = guess;
                const workingPrecision = working.precision();
                do {
                    const tmpPrecision = Math.max(Math.max(guessPrecision, targetPrecision + 2), workingPrecision);
                    const mcTmp = new MathContext(tmpPrecision, RoundingMode.HALF_EVEN);
                    // approx = 0.5 * (approx + fraction / approx)
                    approx = BigDecimal.ONE_HALF.multiply(approx.add(working.divideWithMathContext(approx, mcTmp), mcTmp));
                    guessPrecision *= 2;
                } while (guessPrecision < targetPrecision + 2);
                let result;
                const targetRm = mc.roundingMode;
                if (targetRm === RoundingMode.UNNECESSARY || originalPrecision === 0) {
                    const tmpRm = (targetRm === RoundingMode.UNNECESSARY) ? RoundingMode.DOWN : targetRm;
                    const mcTmp = new MathContext(targetPrecision, tmpRm);
                    result = approx.scaleByPowerOfTen(Math.trunc(-scaleAdjust / 2)).round(mcTmp);
                    // If result*result != this numerically, the square
                    // root isn't exact
                    if (this.subtract(result.square()).compareTo(BigDecimal.ZERO) !== 0) {
                        throw new RangeError('Computed square root not exact.');
                    }
                }
                else {
                    result = approx.scaleByPowerOfTen(Math.trunc(-scaleAdjust / 2)).round(mc);
                    switch (targetRm) {
                        case RoundingMode.DOWN:
                        case RoundingMode.FLOOR:
                            // Check if too big
                            if (result.square().compareTo(this) > 0) {
                                let ulp = result.ulp();
                                // Adjust increment down in case of 1.0 = 10^0
                                // since the next smaller number is only 1/10
                                // as far way as the next larger at exponent
                                // boundaries. Test approx and *not* result to
                                // avoid having to detect an arbitrary power
                                // of ten.
                                if (approx.compareTo(BigDecimal.ONE) === 0) {
                                    ulp = ulp.multiply(BigDecimal.ONE_TENTH);
                                }
                                result = result.subtract(ulp);
                            }
                            break;
                        case RoundingMode.UP:
                        case RoundingMode.CEILING:
                            // Check if too small
                            if (result.square().compareTo(this) < 0) {
                                result = result.add(result.ulp());
                            }
                            break;
                    }
                }
                if (result._scale !== preferredScale) {
                    // The preferred scale of an add is
                    // max(addend.scale(), augend.scale()). Therefore, if
                    // the scale of the result is first minimized using
                    // stripTrailingZeros(), adding a zero of the
                    // preferred scale rounding to the correct precision
                    // will perform the proper scale vs precision
                    // tradeoffs.
                    result = result.stripTrailingZeros().add(zeroWithFinalPreferredScale, new MathContext(originalPrecision, RoundingMode.UNNECESSARY));
                }
                return result;
            }
        }
        /** @internal */
        square() {
            return this.multiply(this);
        }
        /**
         * Returns the size of an ulp, a unit in the last place, of this
         * `BigDecimal`.  An ulp of a nonzero `BigDecimal`
         * value is the positive distance between this value and the
         * `BigDecimal` value next larger in magnitude with the
         * same number of digits.  An ulp of a zero value is numerically
         * equal to 1 with the scale of `this`.  The result is
         * stored with the same scale as `this` so the result
         * for zero and nonzero values is equal to `[1, this.scale()]`.
         *
         * @return the size of an ulp of `this`
         */
        ulp() {
            return BigDecimal.fromInteger2(1, this._scale, 1);
        }
        /**
         * Returns signum of a bigint. If negative -1 returned, if positive 1 returned, if zero 0 returned.
         * @param val
         * @internal
         */
        static bigIntSignum(val) {
            return val > BigDecimal.zeroBigInt ? 1 : (val < BigDecimal.zeroBigInt ? -1 : 0);
        }
        /**
         * Returns a `BigDecimal` which is numerically equal to
         * this one but with any trailing zeros removed from the
         * representation.  For example, stripping the trailing zeros from
         * the `BigDecimal` value `600.0`, which has
         * [`BigInt`, `scale`] components equal to
         * [6000n, 1], yields `6E2` with [`BigInt`, `scale`]
         * components equal to [6n, -2].
         *
         * @return a numerically equal `BigDecimal` with any
         * trailing zeros removed.
         * @throws RangeError if scale from max or min safe integer range.
         */
        stripTrailingZeros() {
            if (this.intCompact === 0 || (this.intVal !== null && BigDecimal.bigIntSignum(this.intVal) === 0)) {
                return BigDecimal.ZERO;
            }
            else if (this.intCompact !== BigDecimal.INFLATED) {
                return BigDecimal.createAndStripZerosToMatchScale(this.intCompact, this._scale, Number.MIN_SAFE_INTEGER);
            }
            else {
                return BigDecimal.createAndStripZerosToMatchScale2(this.intVal, this._scale, Number.MIN_SAFE_INTEGER);
            }
        }
        /**
         * Returns whether this `BigDecimal` is a power of ten(negative or positive).
         * @internal
         */
        isPowerOfTen() {
            return this.unscaledValue() === BigDecimal.oneBigInt;
        }
        /**
         * Returns a `BigInt` whose value is the <i>unscaled
         * value</i> of this `BigDecimal`.  (Computes <code>(this *
         * 10<sup>this.scale()</sup>)</code>.)
         *
         * @return the unscaled value of this `BigDecimal`.
         */
        unscaledValue() {
            return this.inflated();
        }
        /**
         * Returns the <i>scale</i> of this `BigDecimal`.  If zero
         * or positive, the scale is the number of digits to the right of
         * the decimal point.  If negative, the unscaled value of the
         * number is multiplied by ten to the power of the negation of the
         * scale.  For example, a scale of `-3` means the unscaled
         * value is multiplied by 1000.
         *
         * The scale will be kept in the integer range, if cannot error will be thrown.
         *
         * @return the scale of this `BigDecimal`.
         */
        scale() {
            return this._scale;
        }
        /**
         * Returns a BigDecimal whose numerical value is equal to
         * (`this` * 10<sup>n</sup>).  The scale of
         * the result is `(this.scale() - n)`.
         *
         * @param n the exponent power of ten to scale by
         * @return a BigDecimal whose numerical value is equal to
         * (`this` * 10<sup>n</sup>)
         * @throws RangeError if the scale would be outside the range of a safe integer.
         */
        scaleByPowerOfTen(n) {
            BigDecimal.requireInt32('n', n);
            return new BigDecimal(this.intVal, this.intCompact, this.checkScale(this._scale - n), this._precision);
        }
        // #endregion
        // #region Comparison & ordering predicates
        /**
         * Compares this `BigDecimal` numerically with the specified
         * `BigDecimal`.  Two `BigDecimal` objects that are
         * equal in value but have a different scale (like 2.0 and 2.00)
         * are considered equal by this method. Such values are in the
         * same <i>cohort</i>.
         *
         * This method is provided in preference to individual methods for
         * each of the six boolean comparison operators (`<`, `==`,
         * `>`, `>=`, `!=`, `<=`).  The suggested
         * idiom for performing these comparisons is:
         * (x.compareTo(y) &lt;<i>op</i>&gt; 0), where
         * &lt;<i>op</i>&gt; is one of the six comparison operators.

         * @param val value to which this `BigDecimal` is to be compared.
         * This value will be converted to a `BigDecimal` before the operation.
         * See the {@link Big | constructor} to learn more about the conversion.
         * @return -1, 0, or 1 as this `BigDecimal` is numerically
         *          less than, equal to, or greater than `val`.
         * @see {@link sameValue}
         * @see {@link greaterThan}
         * @see {@link greaterThanOrEquals}
         * @see {@link lowerThan}
         * @see {@link lowerThanOrEquals}
         * @example
         * ```ts
         * Big('2.0').compareTo('2.00'); // 0 — equal in value, scale is ignored
         * Big('1').compareTo('2'); // -1
         * [Big('3'), Big('1'), Big('2')].sort((a, b) => a.compareTo(b)); // 1, 2, 3
         * ```
         */
        compareTo(val) {
            val = BigDecimal.convertToBigDecimal(val);
            // Quick path for equal scale and non-inflated case.
            if (this._scale === val._scale) {
                const xs = this.intCompact;
                const ys = val.intCompact;
                if (xs !== BigDecimal.INFLATED && ys !== BigDecimal.INFLATED) {
                    return xs !== ys ? (xs > ys ? 1 : -1) : 0;
                }
            }
            const xsign = this.signum();
            const ysign = val.signum();
            if (xsign !== ysign) {
                return xsign > ysign ? 1 : -1;
            }
            else if (xsign === 0) {
                return 0;
            }
            else {
                const cmp = this.compareMagnitude(val);
                return xsign > 0 ? cmp : -cmp;
            }
        }
        // Readable predicates over compareTo. Every one of these is scale-INSENSITIVE, because
        // compareTo is: `2.0` and `2.00` compare equal. That is the difference from {@link equals},
        // which follows Java and treats them as distinct. When in doubt, these are the ones you
        // want — `equals` surprises people.
        //
        // Each calls compareTo directly rather than delegating to its long-form spelling, so the
        // short and long names cost the same.
        /**
         * Value-equality: true when this and `val` denote the same number, regardless of scale.
         *
         * `Big('2.0').sameValue('2.00')` is `true`, where {@link equals} is `false`.
         *
         * @param val value to compare against. Anything the {@link Big | constructor} accepts;
         * it is converted first.
         * @see {@link equals} for Java's scale-sensitive equality
         * @see {@link compareTo}
         */
        sameValue(val) {
            return this.compareTo(val) === 0;
        }
        /**
         * True when this value is strictly greater than `val`, ignoring scale.
         *
         * @param val value to compare against. Anything the {@link Big | constructor} accepts;
         * it is converted first.
         * @see {@link gt} — the same method under a shorter name
         */
        greaterThan(val) {
            return this.compareTo(val) > 0;
        }
        /** Short name for {@link greaterThan}. */
        gt(val) {
            return this.compareTo(val) > 0;
        }
        /**
         * True when this value is greater than or equal to `val`, ignoring scale.
         *
         * @param val value to compare against. Anything the {@link Big | constructor} accepts;
         * it is converted first.
         * @see {@link gte} — the same method under a shorter name
         */
        greaterThanOrEquals(val) {
            return this.compareTo(val) >= 0;
        }
        /** Short name for {@link greaterThanOrEquals}. */
        gte(val) {
            return this.compareTo(val) >= 0;
        }
        /**
         * True when this value is strictly less than `val`, ignoring scale.
         *
         * @param val value to compare against. Anything the {@link Big | constructor} accepts;
         * it is converted first.
         * @see {@link lt} — the same method under a shorter name
         */
        lowerThan(val) {
            return this.compareTo(val) < 0;
        }
        /** Short name for {@link lowerThan}. */
        lt(val) {
            return this.compareTo(val) < 0;
        }
        /**
         * True when this value is less than or equal to `val`, ignoring scale.
         *
         * @param val value to compare against. Anything the {@link Big | constructor} accepts;
         * it is converted first.
         * @see {@link lte} — the same method under a shorter name
         */
        lowerThanOrEquals(val) {
            return this.compareTo(val) <= 0;
        }
        /** Short name for {@link lowerThanOrEquals}. */
        lte(val) {
            return this.compareTo(val) <= 0;
        }
        // #endregion
        // #region Numeric conversions (number / bigint / exact narrowing)
        /**
         * Converts this BigDecimal to number.
         * @return number for of this BigDecimal
         */
        numberValue() {
            if (this.intCompact !== BigDecimal.INFLATED) {
                if (this._scale === 0) {
                    return this.intCompact;
                }
                else {
                    /*
                     * If both intCompact and the scale can be exactly
                     * represented as double values, perform a single
                     * double multiply or divide to compute the (properly
                     * rounded) result.
                     */
                    if (Math.abs(this.intCompact) < Number.MAX_SAFE_INTEGER) {
                        // Don't have too guard against
                        // Math.abs(MIN_VALUE) because of outer check
                        // against INFLATED.
                        if (this._scale > 0 && this._scale <= BigDecimal.MAX_COMPACT_DIGITS) {
                            return this.intCompact / BigDecimal.NUMBER_10_POW[this._scale];
                        }
                        else if (this._scale < 0 && this._scale >= -BigDecimal.MAX_COMPACT_DIGITS) {
                            return this.intCompact * BigDecimal.NUMBER_10_POW[-this._scale];
                        }
                    }
                }
            }
            // Somewhat inefficient, but guaranteed to work.
            return Number(this.toString());
        }
        /**
         * Converts this `BigDecimal` to a `number`, throwing an error if any
         * information would be lost. This is the safe counterpart of
         * {@link numberValue}, which silently rounds to the nearest `number`;
         * analogous to Java's `*ValueExact` family (compare {@link toBigIntExact}).
         *
         * The conversion is considered exact when converting the returned
         * `number` back to a `BigDecimal` yields a value equal to this one, i.e.
         * `Big(this.numberValueExact())` equals `this` by {@link compareTo}.
         *
         * @return a `number` that converts back to a `BigDecimal` equal to this one.
         * @throws RangeError if this `BigDecimal` has no exact `number`
         *         representation.
         */
        numberValueExact() {
            const value = this.numberValue();
            if (!Number.isFinite(value) || this.compareTo(BigDecimal.fromValue(value)) !== 0) {
                throw new RangeError('Value does not have an exact number representation');
            }
            return value;
        }
        /**
         * Alias for {@link numberValue} under the JDK name
         * `BigDecimal.doubleValue()`, for drop-in familiarity when porting Java
         * code. JS `number` is an IEEE 754 double, so the semantics are identical.
         *
         * @return this `BigDecimal` converted to a `number`.
         * @see {@link numberValue}
         */
        doubleValue() {
            return this.numberValue();
        }
        /**
         * Converts this `BigDecimal` to a `bigint` within Java `long` range,
         * checking for lost information. Faithful port of the JDK's
         * `longValueExact()`: throws if this `BigDecimal` has a nonzero
         * fractional part or is out of the range
         * [-2<sup>63</sup>, 2<sup>63</sup>-1].
         *
         * Returns `bigint` rather than `number` because Java `long` exceeds the
         * safe-integer range of `number`; see {@link intValueExact} for a
         * `number`-returning variant.
         *
         * @return this `BigDecimal` converted to a `bigint`.
         * @throws RangeError if `this` has a nonzero fractional part or will not
         *         fit in a Java `long`.
         * @example
         * ```ts
         * Big('123').longValueExact(); // 123n
         * Big('1e30').longValueExact(); // throws RangeError
         * ```
         */
        longValueExact() {
            // Fast path for zero-scale compacts; every safe integer fits in a long.
            if (this.intCompact !== BigDecimal.INFLATED && this._scale === 0) {
                return BigInt(this.intCompact);
            }
            // More than 19 digits in the integer part cannot possibly fit.
            if (this.precision() - this._scale > 19) {
                throw new RangeError('Overflow');
            }
            // Throws RangeError if there is a nonzero fractional part.
            const value = this.setScale(0, RoundingMode.UNNECESSARY).inflated();
            if (value < BigDecimal.longMinValue || value > BigDecimal.longMaxValue) {
                throw new RangeError('Overflow');
            }
            return value;
        }
        /**
         * Converts this `BigDecimal` to a 32-bit integer `number`, checking for
         * lost information. Faithful port of the JDK's `intValueExact()`: throws
         * if this `BigDecimal` has a nonzero fractional part or is out of the
         * range [-2<sup>31</sup>, 2<sup>31</sup>-1].
         *
         * @return this `BigDecimal` converted to a `number`.
         * @throws RangeError if `this` has a nonzero fractional part or will not
         *         fit in a 32-bit integer.
         * @example
         * ```ts
         * Big('42.000').intValueExact(); // 42
         * Big('42.5').intValueExact(); // throws RangeError
         * ```
         */
        intValueExact() {
            const value = this.longValueExact();
            if (value < BigInt(BigDecimal.MIN_INT_VALUE) || value > BigInt(BigDecimal.MAX_INT_VALUE)) {
                throw new RangeError('Overflow');
            }
            return Number(value);
        }
        /**
         * Converts this `BigDecimal` to a 16-bit integer `number`, checking for
         * lost information. Faithful port of the JDK's `shortValueExact()`:
         * throws if this `BigDecimal` has a nonzero fractional part or is out of
         * the range [-32768, 32767].
         *
         * @return this `BigDecimal` converted to a `number`.
         * @throws RangeError if `this` has a nonzero fractional part or will not
         *         fit in a 16-bit integer.
         */
        shortValueExact() {
            const value = this.longValueExact();
            if (value < BigInt(-32768) || value > BigInt(32767)) {
                throw new RangeError('Overflow');
            }
            return Number(value);
        }
        /**
         * Converts this `BigDecimal` to an 8-bit integer `number`, checking for
         * lost information. Faithful port of the JDK's `byteValueExact()`: throws
         * if this `BigDecimal` has a nonzero fractional part or is out of the
         * range [-128, 127].
         *
         * @return this `BigDecimal` converted to a `number`.
         * @throws RangeError if `this` has a nonzero fractional part or will not
         *         fit in an 8-bit integer.
         */
        byteValueExact() {
            const value = this.longValueExact();
            if (value < BigInt(-128) || value > BigInt(127)) {
                throw new RangeError('Overflow');
            }
            return Number(value);
        }
        // #endregion
        // #region round, setScale, plus, pow, abs (+ division-rounding internals)
        /**
         * Returns a `BigDecimal` rounded according to the
         * `MathContext` settings.  If the precision setting is 0 then
         * no rounding takes place.
         *
         * The effect of this method is identical to that of the
         * {@link plus} method.
         *
         * @param mc the context to use.
         * @return a `BigDecimal` rounded according to the
         *         `MathContext` settings.
         * @see    {@link plus}
         * @example
         * ```ts
         * Big('123.456').round(MC(4)).toString(); // '123.5' — 4 significant digits
         * Big('123.456').round(MC(2, RoundingMode.FLOOR)).toString(); // '1.2E+2'
         * ```
         */
        round(mc) {
            mc = BigDecimal.normalizeMathContext(mc);
            return this.plus(mc);
        }
        /**
         * Returns a `BigDecimal` whose scale is the specified
         * value, and whose unscaled value is determined by multiplying or
         * dividing this `BigDecimal`'s unscaled value by the
         * appropriate power of ten to maintain its overall value.  If the
         * scale is reduced by the operation, the unscaled value must be
         * divided (rather than multiplied), and the value may be changed;
         * in this case, the specified rounding mode is applied to the
         * division.
         *
         *
         * @param newScale scale of the `BigDecimal` value to be returned.
         * @param roundingMode The rounding mode to apply. By default it is set to `UNNECESSARY`.
         * @return a `BigDecimal` whose scale is the specified value,
         *         and whose unscaled value is determined by multiplying or
         *         dividing this `BigDecimal`'s unscaled value by the
         *         appropriate power of ten to maintain its overall value.
         * @throws RangeError if roundingMode is `UNNECESSARY`
         *         and the specified scaling operation would require
         *         rounding.
         * @see {@link RoundingMode}
         * @example
         * ```ts
         * Big('2.345').setScale(2, RoundingMode.HALF_UP).toString(); // '2.35'
         * Big('2').setScale(2).toString(); // '2.00' — add trailing zeros (exact, no rounding)
         * Big('2.345').setScale(2, RoundingMode.HALF_EVEN).toString(); // '2.34'
         * ```
         */
        setScale(newScale, roundingMode = RoundingMode.UNNECESSARY) {
            BigDecimal.requireRoundingMode(roundingMode);
            BigDecimal.requireInt32('Scale', newScale);
            const oldScale = this._scale;
            if (newScale === oldScale) // easy case
                return this;
            if (this.signum() === 0) // zero can have any scale
                return BigDecimal.zeroValueOf(newScale);
            if (this.intCompact !== BigDecimal.INFLATED) {
                let rs = this.intCompact;
                if (newScale > oldScale) {
                    const raise = this.checkScale(newScale - oldScale);
                    if ((rs = BigDecimal.integerMultiplyPowerTen(rs, raise)) !== BigDecimal.INFLATED) {
                        return BigDecimal.fromInteger3(rs, newScale);
                    }
                    const rb = this.bigMultiplyPowerTen(raise);
                    return new BigDecimal(rb, BigDecimal.INFLATED, newScale, (this._precision > 0) ? this._precision + raise : 0);
                }
                else {
                    // newScale < oldScale -- drop some digits
                    // Can't predict the precision due to the effect of rounding.
                    const drop = this.checkScale(oldScale - newScale);
                    if (drop < BigDecimal.TEN_POWERS_TABLE.length) {
                        return BigDecimal.divideAndRound2(rs, BigDecimal.TEN_POWERS_TABLE[drop], newScale, roundingMode, newScale);
                    }
                    else {
                        return BigDecimal.divideAndRound3(this.inflated(), BigDecimal.bigTenToThe(drop), newScale, roundingMode, newScale);
                    }
                }
            }
            else {
                if (newScale > oldScale) {
                    const raise = this.checkScale(newScale - oldScale);
                    const rb = BigDecimal.bigMultiplyPowerTen3(this.intVal, raise);
                    return new BigDecimal(rb, BigDecimal.INFLATED, newScale, (this._precision > 0) ? this._precision + raise : 0);
                }
                else {
                    // newScale < oldScale -- drop some digits
                    // Can't predict the precision due to the effect of rounding.
                    const drop = this.checkScale(oldScale - newScale);
                    if (drop < BigDecimal.TEN_POWERS_TABLE.length)
                        return BigDecimal.divideAndRound4(this.intVal, BigDecimal.TEN_POWERS_TABLE[drop], newScale, roundingMode, newScale);
                    else
                        return BigDecimal.divideAndRound3(this.intVal, BigDecimal.bigTenToThe(drop), newScale, roundingMode, newScale);
                }
            }
        }
        /**
         * Returns a `BigDecimal` whose value is `(+this)`,
         * with rounding according to the context settings.
         *
         * The effect of this method is identical to that of the {@link round} method.
         *
         * @param mc the context to use.
         * @return `this`, rounded as necessary.  A zero result will
         *         have a scale of 0.
         * @see    {@link round}
         */
        plus(mc) {
            if (mc !== undefined)
                mc = BigDecimal.normalizeMathContext(mc);
            if (!mc)
                return this;
            if (mc.precision === 0) // no rounding please
                return this;
            return BigDecimal.doRound(this, mc);
        }
        /**
         * Returns a `BigDecimal` whose value is
         * <code>(this<sup>n</sup>)</code>.  The current implementation uses
         * the core algorithm defined in ANSI standard X3.274-1996 with
         * rounding according to the context settings.  In general, the
         * returned numerical value is within two ulps of the exact
         * numerical value for the chosen precision.
         *
         * The X3.274-1996 algorithm is:
         *
         * * An `RangeError` exception is thrown if
         *     * `abs(n)` > 999999999
         *     * `mc.precision == 0` and `n < 0`
         *     * `mc.precision > 0` and `n` has more than
         *    `mc.precision` decimal digits
         *
         * * if `n` is zero, a BigDecimal with value 1 is returned even if
         * `this` is zero, otherwise

         *     * if `n` is positive, the result is calculated via
         *   the repeated squaring technique into a single accumulator.
         *   The individual multiplications with the accumulator use the
         *   same math context settings as in `mc` except for a
         *   precision increased to `mc.precision + elength + 1`
         *   where `elength` is the number of decimal digits in
         *   `n`.
         *
         *     * if `n` is negative, the result is calculated as if
         *   `n` were positive; this value is then divided into one
         *   using the working precision specified above.
         *
         *     * The final value from either the positive or negative case
         *   is then rounded to the destination precision.
         *
         * @param n power to raise this `BigDecimal` to.
         * @param mc the context to use.
         * @return <code>this<sup>n</sup></code> using the ANSI standard X3.274-1996
         *         algorithm
         * @throws RangeError if the result is inexact but the
         *         rounding mode is `UNNECESSARY`, or `n` is out
         *         of range.
         */
        pow(n, mc) {
            BigDecimal.requireInteger('Exponent', n);
            if (mc !== undefined)
                mc = BigDecimal.normalizeMathContext(mc);
            if (!mc || (mc && mc.precision === 0)) {
                if (n < 0 || n > 999999999)
                    throw new RangeError('Invalid operation');
                // No need to calculate pow(n) if result will over/underflow.
                // Don't attempt to support "supernormal" numbers.
                const newScale = this.checkScale(this._scale * n);
                return BigDecimal.fromBigInt5(this.inflated() ** BigInt(n), newScale, 0);
            }
            if (n < -999999999 || n > 999999999)
                throw new RangeError('Invalid operation');
            if (n === 0) // x**0 == 1 in X3.274
                return BigDecimal.ONE;
            let workmc = mc; // working settings
            let mag = Math.abs(n); // magnitude of n
            if (mc.precision > 0) {
                const elength = BigDecimal.integerDigitLength(mag); // length of n in digits
                if (elength > mc.precision) // X3.274 rule
                    throw new RangeError('Invalid operation');
                workmc = new MathContext(mc.precision + elength + 1, mc.roundingMode);
            }
            // ready to carry out power calculation...
            let acc = BigDecimal.ONE; // accumulator
            let seenbit = false; // set once we've seen a 1-bit
            for (let i = 1;; i++) { // for each bit [top bit ignored]
                mag <<= 1; // shift left 1 bit
                if (mag < 0) { // top bit is set
                    seenbit = true; // OK, we're off
                    acc = acc.multiply(this, workmc); // acc=acc*x
                }
                if (i === 31)
                    break; // that was the last bit
                if (seenbit)
                    acc = acc.multiply(acc, workmc); // acc=acc*acc [square]
                // else (!seenbit) no point in squaring ONE
            }
            // if negative n, calculate the reciprocal using working precision
            if (n < 0) // [hence mc.precision>0]
                acc = BigDecimal.ONE.divideWithMathContext(acc, workmc);
            // round to final precision and strip zeros
            return BigDecimal.doRound(acc, mc);
        }
        /**
         * Returns a `BigDecimal` whose value is the absolute value
         * of this `BigDecimal`, with rounding according to the
         * context settings.
         *
         * @param mc the context to use.
         * @return absolute value, rounded as necessary.
         */
        abs(mc) {
            if (mc !== undefined)
                mc = BigDecimal.normalizeMathContext(mc);
            return this.signum() < 0 ? this.negate(mc) : this.plus(mc);
        }
        /**
         * Internally used for division operation for division `number`
         * by `number`.
         * The returned `BigDecimal` object is the quotient whose scale is set
         * to the passed in scale. If the remainder is not zero, it will be rounded
         * based on the passed in roundingMode. Also, if the remainder is zero and
         * the last parameter, i.e. preferredScale is NOT equal to scale, the
         * trailing zeros of the result is stripped to match the preferredScale.
         * @internal
         */
        static divideAndRound2(ldividend, ldivisor, scale, roundingMode, preferredScale) {
            const q = Math.trunc(ldividend / ldivisor);
            if (roundingMode === RoundingMode.DOWN && scale === preferredScale)
                return BigDecimal.fromInteger3(q, scale);
            const r = ldividend % ldivisor;
            const qsign = ((ldividend < 0) === (ldivisor < 0)) ? 1 : -1; // quotient sign
            if (r !== 0) {
                const increment = BigDecimal.needIncrement(ldivisor, roundingMode, qsign, q, r);
                return BigDecimal.fromInteger3((increment ? q + qsign : q), scale);
            }
            else {
                if (preferredScale !== scale)
                    return BigDecimal.createAndStripZerosToMatchScale(q, scale, preferredScale);
                else
                    return BigDecimal.fromInteger3(q, scale);
            }
        }
        /**
         * Tests if quotient has to be incremented according the roundingMode
         * @internal
         */
        static needIncrement(ldivisor, roundingMode, qsign, q, r) {
            let cmpFracHalf;
            if (r <= BigDecimal.HALF_NUMBER_MIN_VALUE || r > BigDecimal.HALF_NUMBER_MAX_VALUE) {
                cmpFracHalf = 1; // 2 * r can't fit into long
            }
            else {
                cmpFracHalf = BigDecimal.integerCompareMagnitude(2 * r, ldivisor);
            }
            return BigDecimal.commonNeedIncrement(roundingMode, qsign, cmpFracHalf, (q & 1) !== 0);
        }
        /**
         * Shared logic of need increment computation.
         * @internal
         */
        static commonNeedIncrement(roundingMode, qsign, cmpFracHalf, oddQuot) {
            switch (roundingMode) {
                case RoundingMode.UNNECESSARY:
                    throw new RangeError('Rounding necessary');
                case RoundingMode.UP: // Away from zero
                    return true;
                case RoundingMode.DOWN: // Towards zero
                    return false;
                case RoundingMode.CEILING: // Towards +infinity
                    return qsign > 0;
                case RoundingMode.FLOOR: // Towards -infinity
                    return qsign < 0;
                default: // Some kind of half-way rounding
                    if (cmpFracHalf < 0) // We're closer to higher digit
                        return false;
                    else if (cmpFracHalf > 0) // We're closer to lower digit
                        return true;
                    else { // half-way
                        switch (roundingMode) {
                            case RoundingMode.HALF_DOWN:
                                return false;
                            case RoundingMode.HALF_UP:
                                return true;
                            case RoundingMode.HALF_EVEN:
                                return oddQuot;
                            default:
                                throw new RangeError(`Unexpected rounding mode ${RoundingMode[roundingMode]}`);
                        }
                    }
            }
        }
        /** @internal */
        static integerCompareMagnitude(x, y) {
            if (x < 0)
                x = -x;
            if (y < 0)
                y = -y;
            return (x < y) ? -1 : ((x === y) ? 0 : 1);
        }
        /**
         * Compares magnitudes of two bigints if x < y returns -1, if equal 0 if x > y, 1.
         * @param x
         * @param y
         * @internal
         */
        static bigIntCompareMagnitude(x, y) {
            if (x < BigDecimal.zeroBigInt)
                x = -x;
            if (y < BigDecimal.zeroBigInt)
                y = -y;
            return (x < y) ? -1 : ((x === y) ? 0 : 1);
        }
        /**
         * Converts a bigint to bigdecimal
         * @param bigInt bigint
         * @param qsign sign
         * @param scale scale
         * @internal
         */
        static bigIntToBigDecimal(bigInt, qsign, scale) {
            if (bigInt <= Number.MAX_SAFE_INTEGER && bigInt >= Number.MIN_SAFE_INTEGER) {
                const numberForm = qsign * Number(bigInt);
                // MIN_SAFE_INTEGER is the INFLATED sentinel; that value must carry its bigint form.
                if (numberForm !== BigDecimal.INFLATED) {
                    return new BigDecimal(null, numberForm, scale, 0);
                }
                return new BigDecimal(BigInt(qsign) * bigInt, BigDecimal.INFLATED, scale, 0);
            }
            else {
                return new BigDecimal(BigInt(qsign) * bigInt, BigDecimal.INFLATED, scale, 0);
            }
        }
        /**
         * Converts a bigint to number, returns INFLATED if it won't be a safe integer
         * @param bigInt bigint
         * @param qsign sign number
         * @internal
         */
        static bigIntToCompactValue(bigInt, qsign) {
            if (bigInt <= Number.MAX_SAFE_INTEGER && bigInt >= Number.MIN_SAFE_INTEGER) {
                return qsign * Number(bigInt);
            }
            else {
                return BigDecimal.INFLATED;
            }
        }
        /**
         * Internally used for division operation for division `BigInt`
         * by `BigInt`.
         * The returned `BigDecimal` object is the quotient whose scale is set
         * to the passed in scale. If the remainder is not zero, it will be rounded
         * based on the passed in roundingMode. Also, if the remainder is zero and
         * the last parameter, i.e. preferredScale is NOT equal to scale, the
         * trailing zeros of the result is stripped to match the preferredScale.
         * @internal
         */
        static divideAndRound3(bdividend, bdivisor, scale, roundingMode, preferredScale) {
            // quotient sign
            const qsign = (BigDecimal.bigIntSignum(bdividend) !== BigDecimal.bigIntSignum(bdivisor)) ? -1 : 1;
            if (bdividend < BigDecimal.zeroBigInt)
                bdividend = -bdividend;
            if (bdivisor < BigDecimal.zeroBigInt)
                bdivisor = -bdivisor;
            let mq = bdividend / bdivisor;
            const mr = bdividend % bdivisor;
            // record remainder is zero or not
            const isRemainderZero = mr === BigDecimal.zeroBigInt;
            if (!isRemainderZero) {
                if (BigDecimal.needIncrement2(bdivisor, roundingMode, qsign, mq, mr)) {
                    mq += BigDecimal.oneBigInt;
                }
                return BigDecimal.bigIntToBigDecimal(mq, qsign, scale);
            }
            else {
                if (preferredScale !== scale) {
                    const compactVal = BigDecimal.bigIntToCompactValue(mq, qsign);
                    if (compactVal !== BigDecimal.INFLATED) {
                        return BigDecimal.createAndStripZerosToMatchScale(compactVal, scale, preferredScale);
                    }
                    const intVal = BigInt(qsign) * mq;
                    return BigDecimal.createAndStripZerosToMatchScale2(intVal, scale, preferredScale);
                }
                else {
                    return BigDecimal.bigIntToBigDecimal(mq, qsign, scale);
                }
            }
        }
        /**
         * Tests if quotient has to be incremented according the roundingMode
         * @internal
         */
        static needIncrement2(mdivisor, roundingMode, qsign, mq, mr) {
            // compareHalf and the parity test each cost a bigint operation; only the
            // half-way modes read cmpFracHalf and only a HALF_EVEN tie reads parity.
            const cmpFracHalf = roundingMode >= RoundingMode.HALF_UP && roundingMode <= RoundingMode.HALF_EVEN ?
                BigDecimal.compareHalf(mr, mdivisor) : 1;
            const oddQuot = roundingMode === RoundingMode.HALF_EVEN && cmpFracHalf === 0 &&
                mq % BigDecimal.twoBigInt === BigDecimal.oneBigInt;
            return BigDecimal.commonNeedIncrement(roundingMode, qsign, cmpFracHalf, oddQuot);
        }
        /**
         * Compares half of second with first
         * @param first
         * @param second
         * @private
         */
        static compareHalf(first, second) {
            // Double `first` rather than halving `second`. BigInt division truncates, so
            // `second / 2n` loses the .5 for an odd divisor and a remainder of
            // floor(second / 2) — which is strictly below half — compared equal to it.
            // That misreported a near-tie as an exact tie, so HALF_UP rounded away from
            // zero and HALF_EVEN consulted quotient parity, both incorrectly. Only
            // HALF_DOWN was unaffected, since it treats an exact tie as "round down"
            // anyway. Doubling is exact and matches what the compact paths
            // (needIncrement / needIncrement3) already do.
            return BigDecimal.bigIntCompareMagnitude(first * BigDecimal.twoBigInt, second);
        }
        /**
         * Internally used for division operation for division `BigInt`
         * by `number`.
         * The returned `BigDecimal` object is the quotient whose scale is set
         * to the passed in scale. If the remainder is not zero, it will be rounded
         * based on the passed in roundingMode. Also, if the remainder is zero and
         * the last parameter, i.e. preferredScale is NOT equal to scale, the
         * trailing zeros of the result is stripped to match the preferredScale.
         * @internal
         */
        static divideAndRound4(bdividend, ldivisor, scale, roundingMode, preferredScale) {
            const divisorNegative = ldivisor < 0;
            const dividendSignum = BigDecimal.bigIntSignum(bdividend);
            if (divisorNegative)
                ldivisor *= -1;
            if (dividendSignum === -1)
                bdividend = -bdividend;
            const bdivisor = BigInt(ldivisor);
            let mq = bdividend / bdivisor;
            let mr;
            const bDividendNumber = Number(bdividend);
            if (Number.isSafeInteger(bDividendNumber)) {
                mr = bDividendNumber % ldivisor;
            }
            else {
                mr = Number(bdividend % bdivisor);
            }
            // record remainder is zero or not
            const isRemainderZero = mr === 0;
            // quotient sign
            const qsign = divisorNegative ? -dividendSignum : dividendSignum;
            if (!isRemainderZero) {
                if (BigDecimal.needIncrement3(ldivisor, roundingMode, qsign, mq, mr)) {
                    mq += BigDecimal.oneBigInt;
                }
                return BigDecimal.bigIntToBigDecimal(mq, qsign, scale);
            }
            else {
                if (preferredScale !== scale) {
                    const compactVal = BigDecimal.bigIntToCompactValue(mq, qsign);
                    if (compactVal !== BigDecimal.INFLATED) {
                        return BigDecimal.createAndStripZerosToMatchScale(compactVal, scale, preferredScale);
                    }
                    const intVal = BigInt(qsign) * mq;
                    return BigDecimal.createAndStripZerosToMatchScale2(intVal, scale, preferredScale);
                }
                else {
                    return BigDecimal.bigIntToBigDecimal(mq, qsign, scale);
                }
            }
        }
        /**
         * Tests if quotient has to be incremented according the roundingMode
         * @internal
         */
        static needIncrement3(ldivisor, roundingMode, qsign, mq, r) {
            let cmpFracHalf;
            if (r <= BigDecimal.HALF_NUMBER_MIN_VALUE || r > BigDecimal.HALF_NUMBER_MAX_VALUE) {
                cmpFracHalf = 1;
            }
            else {
                cmpFracHalf = BigDecimal.integerCompareMagnitude(2 * r, ldivisor);
            }
            // The parity test costs a bigint operation; only a HALF_EVEN tie reads it.
            const oddQuot = roundingMode === RoundingMode.HALF_EVEN && cmpFracHalf === 0 &&
                mq % BigDecimal.twoBigInt === BigDecimal.oneBigInt;
            return BigDecimal.commonNeedIncrement(roundingMode, qsign, cmpFracHalf, oddQuot);
        }
        // #endregion
        // #region movePoint & min / max / clamp
        /**
         * Returns a `BigDecimal` which is equivalent to this one
         * with the decimal point moved `n` places to the left.  If
         * `n` is non-negative, the call merely adds `n` to
         * the scale.  If `n` is negative, the call is equivalent
         * to `movePointRight(-n)`.  The `BigDecimal`
         * returned by this call has value <code>(this &times;
         * 10<sup>-n</sup>)</code> and scale `max(this.scale()+n,
         * 0)`.
         *
         * @param n number of places to move the decimal point to the left.
         * @return a `BigDecimal` which is equivalent to this one with the
         *         decimal point moved `n` places to the left.
         * @throws RangeError if scale overflows.
         */
        movePointLeft(n) {
            BigDecimal.requireInt32('n', n);
            if (n === 0 && this._scale >= 0)
                return this;
            // Cannot use movePointRight(-n) in case of n==BigDecimal.MIN_INT_VALUE
            const newScale = this.checkScale(this._scale + n);
            const num = new BigDecimal(this.intVal, this.intCompact, newScale, 0);
            return num._scale < 0 ? num.setScale(0, RoundingMode.UNNECESSARY) : num;
        }
        /**
         * Returns a `BigDecimal` which is equivalent to this one
         * with the decimal point moved `n` places to the right.
         * If `n` is non-negative, the call merely subtracts
         * `n` from the scale.  If `n` is negative, the call
         * is equivalent to `movePointLeft(-n)`.  The
         * `BigDecimal` returned by this call has value <code>(this
         * &times; 10<sup>n</sup>)</code> and scale `max(this.scale()-n, 0)`.
         *
         * @param n number of places to move the decimal point to the right.
         * @return a `BigDecimal` which is equivalent to this one
         *         with the decimal point moved `n` places to the right.
         * @throws RangeError if scale overflows.
         */
        movePointRight(n) {
            BigDecimal.requireInt32('n', n);
            if (n === 0 && this._scale >= 0)
                return this;
            // Cannot use movePointLeft(-n) in case of n==BigDecimal.MIN_INT_VALUE
            const newScale = this.checkScale(this._scale - n);
            const num = new BigDecimal(this.intVal, this.intCompact, newScale, 0);
            return num._scale < 0 ? num.setScale(0, RoundingMode.UNNECESSARY) : num;
        }
        /**
         * Returns the minimum of this `BigDecimal` and `val`.
         *
         * @param val value with which the minimum is to be computed. This value will
         * be converted to a `BigDecimal` before the operation.
         * See the {@link Big | constructor} to learn more about the conversion.
         * @return the `BigDecimal` whose value is the lesser of this
         *         `BigDecimal` and `val`.  If they are equal,
         *         as defined by the {@link compareTo}
         *         method, `this` is returned.
         * @see    {@link compareTo}
         */
        min(val) {
            const other = BigDecimal.convertToBigDecimal(val);
            return (this.compareTo(other) <= 0 ? this : other);
        }
        /**
         * Returns the maximum of this `BigDecimal` and `val`.
         *
         * @param val value with which the maximum is to be computed. This value will
         * be converted to a `BigDecimal` before the operation.
         * See the {@link Big | constructor} to learn more about the conversion.
         * @return the `BigDecimal` whose value is the greater of this
         *         `BigDecimal` and `val`.  If they are equal,
         *         as defined by the {@link compareTo}
         *         method, `this` is returned.
         * @see    {@link compareTo}
         */
        max(val) {
            const other = BigDecimal.convertToBigDecimal(val);
            return (this.compareTo(other) >= 0 ? this : other);
        }
        /**
         * Returns this `BigDecimal` clamped to the range `[min, max]`:
         * `min` if this is less than `min`, `max` if this is greater than
         * `max`, and `this` otherwise. Comparison is by {@link compareTo},
         * so scale is ignored (`0.0` fits the range `['0', '1']`).
         *
         * This is a JS-convention convenience with no `java.math.BigDecimal`
         * equivalent (it mirrors Java 21's `Math.clamp`).
         *
         * @param min lower bound, inclusive. This value will be converted to a
         * `BigDecimal` before the operation.
         * See the {@link Big | constructor} to learn more about the conversion.
         * @param max upper bound, inclusive. Converted like `min`.
         * @return this `BigDecimal` if it is within the range, otherwise the
         *         nearer of `min` and `max`.
         * @throws RangeError if `min` is greater than `max`.
         * @example
         * ```ts
         * Big('11.5').clamp(0, 10).toString(); // '10'
         * Big('-3').clamp('0.5', '10').toString(); // '0.5'
         * Big('7').clamp(0n, 10n).toString(); // '7'
         * ```
         */
        clamp(min, max) {
            const lower = BigDecimal.convertToBigDecimal(min);
            const upper = BigDecimal.convertToBigDecimal(max);
            if (lower.compareTo(upper) > 0) {
                throw new RangeError(`Clamp min ${lower.toString()} is greater than max ${upper.toString()}`);
            }
            if (this.compareTo(lower) < 0)
                return lower;
            if (this.compareTo(upper) > 0)
                return upper;
            return this;
        }
        // #endregion
        // #region String formatting, JSON & serialization
        /**
         * Returns the string representation of this `BigDecimal`,
         * using scientific notation if an exponent is needed.
         *
         * A standard canonical string form of the `BigDecimal`
         * is created as though by the following steps: first, the
         * absolute value of the unscaled value of the `BigDecimal`
         * is converted to a string in base ten using the characters
         * '0' through '9' with no leading zeros (except
         * if its value is zero, in which case a single '0'
         * character is used).
         *
         * Next, an <i>adjusted exponent</i> is calculated; this is the
         * negated scale, plus the number of characters in the converted
         * unscaled value, less one.  That is,
         * `-scale+(ulength-1)`, where `ulength` is the
         * length of the absolute value of the unscaled value in decimal
         * digits (its <i>precision</i>).
         *
         * If the scale is greater than or equal to zero and the
         * adjusted exponent is greater than or equal to `-6`, the
         * number will be converted to a character form without using
         * exponential notation.  In this case, if the scale is zero then
         * no decimal point is added and if the scale is positive a
         * decimal point will be inserted with the scale specifying the
         * number of characters to the right of the decimal point.
         * '0' characters are added to the left of the converted
         * unscaled value as necessary.  If no character precedes the
         * decimal point after this insertion then a conventional
         * '0' character is prefixed.
         *
         * Otherwise (that is, if the scale is negative, or the
         * adjusted exponent is less than `-6`), the number will be
         * converted to a character form using exponential notation.  In
         * this case, if the converted `BigInt` has more than
         * one digit a decimal point is inserted after the first digit.
         * An exponent in character form is then suffixed to the converted
         * unscaled value (perhaps with inserted decimal point); this
         * comprises the letter 'E' followed immediately by the
         * adjusted exponent converted to a character form.  The latter is
         * in base ten, using the characters '0' through
         * '9' with no leading zeros, and is always prefixed by a
         * sign character '-' (<code>'&#92;u002D'</code>) if the
         * adjusted exponent is negative, '+'
         * (<code>'&#92;u002B'</code>) otherwise).
         *
         * Finally, the entire string is prefixed by a minus sign
         * character '-' (<code>'&#92;u002D'</code>) if the unscaled
         * value is less than zero.  No sign character is prefixed if the
         * unscaled value is zero or positive.
         *
         * **Examples:**
         * For each representation [<i>unscaled value</i>, <i>scale</i>]
         * on the left, the resulting string is shown on the right.
         * <pre>
         * [123,0]      "123"
         * [-123,0]     "-123"
         * [123,-1]     "1.23E+3"
         * [123,-3]     "1.23E+5"
         * [123,1]      "12.3"
         * [123,5]      "0.00123"
         * [123,10]     "1.23E-8"
         * [-123,12]    "-1.23E-10"
         * </pre>
         *
         * **Notes:**
         *
         * * There is a one-to-one mapping between the distinguishable
         * `BigDecimal` values and the result of this conversion.
         * That is, every distinguishable `BigDecimal` value
         * (unscaled value and scale) has a unique string representation
         * as a result of using `toString`.  If that string
         * representation is converted back to a `BigDecimal` using
         * the string constructor, then the original
         * value will be recovered.
         *
         * * The {@link toEngineeringString} method may be used for
         * presenting numbers with exponents in engineering notation, and the
         * {@link setScale} method may be used for
         * rounding a `BigDecimal` so it has a known number of digits after
         * the decimal point.
         *
         * @return string representation of this `BigDecimal`.
         */
        toString() {
            let sc = this.stringCache;
            if (sc === undefined) {
                this.stringCache = sc = this.layoutString(true);
            }
            return sc;
        }
        /**
         * Makes Node.js `console.log` and `util.inspect` print the numeric value
         * (e.g. `BigDecimal('1.23')`) instead of the internal fields.
         * @internal
         */
        [inspectCustomSymbol]() {
            return 'BigDecimal(\'' + this.toString() + '\')';
        }
        /**
         * Coerces this `BigDecimal` when JS needs a primitive: the `'string'` and
         * `'default'` hints (template literals, string concatenation, `String(x)`)
         * return the exact {@link toString} value; the `'number'` hint (`+x`, `x * 2`,
         * `Math.max`) returns {@link numberValue}, which is **lossy** for values that
         * do not fit a double. Use {@link numberValue} / {@link toString} explicitly
         * when the coercion path is not obvious.
         * @internal
         */
        [Symbol.toPrimitive](hint) {
            return hint === 'number' ? this.numberValue() : this.toString();
        }
        /**
         * Returns a string representation of this `BigDecimal`,
         * using engineering notation if an exponent is needed.
         *
         * Returns a string that represents the `BigDecimal` as
         * described in the {@link toString} method, except that if
         * exponential notation is used, the power of ten is adjusted to
         * be a multiple of three (engineering notation) such that the
         * integer part of nonzero values will be in the range 1 through
         * 999.  If exponential notation is used for zero values, a
         * decimal point and one or two fractional zero digits are used so
         * that the scale of the zero value is preserved.  Note that
         * unlike the output of {@link toString}, the output of this
         * method is <em>not</em> guaranteed to recover the same [number,
         * scale] pair of this `BigDecimal` if the output string is
         * converting back to a `BigDecimal` using the string constructor.
         * The result of this method meets the weaker constraint of always producing a numerically equal
         * result from applying the string constructor to the method's output.
         *
         * @return string representation of this `BigDecimal`, using
         *         engineering notation if an exponent is needed.
         */
        toEngineeringString() {
            return this.layoutString(false);
        }
        /**
         * Returns absolute value of a bigint
         * @internal
         */
        static bigIntAbs(val) {
            if (val < BigDecimal.zeroBigInt) {
                return -val;
            }
            else
                return val;
        }
        /**
         * Lay out this `BigDecimal` into a string.
         *
         * @param sci `true` for Scientific exponential notation;
         *            `false` for Engineering
         * @return string with canonical string representation of this
         * `BigDecimal`
         * @internal
         */
        layoutString(sci) {
            if (this._scale === 0) // zero scale is trivial
                return (this.intCompact !== BigDecimal.INFLATED) ? this.intCompact.toString() : this.intVal.toString();
            if (this._scale === 2 && this.intCompact >= 0 && this.intCompact < Number.MAX_SAFE_INTEGER) {
                // currency fast path
                const lowInt = this.intCompact % 100;
                const highInt = Math.trunc(this.intCompact / 100);
                return (highInt.toString() + '.' + BigDecimal.DIGIT_TENS[lowInt] + BigDecimal.DIGIT_ONES[lowInt]);
            }
            let coeff;
            const offset = 0; // offset is the starting index for coeff array
            // Get the significand as an absolute value
            if (this.intCompact !== BigDecimal.INFLATED) {
                coeff = Math.abs(this.intCompact).toString();
            }
            else {
                coeff = BigDecimal.bigIntAbs(this.intVal).toString();
            }
            // Construct a string.
            let str = '';
            if (this.signum() < 0) // prefix '-' if negative
                str += '-';
            const coeffLen = coeff.length - offset;
            let adjusted = -this._scale + (coeffLen - 1);
            if ((this._scale >= 0) && (adjusted >= -6)) { // plain number
                let pad = this._scale - coeffLen; // count of padding zeros
                if (pad >= 0) { // 0.xxx form
                    str += '0';
                    str += '.';
                    for (; pad > 0; pad--) {
                        str += '0';
                    }
                    str += coeff.substr(offset, coeffLen);
                }
                else { // xx.xx form
                    str += coeff.substr(offset, -pad);
                    str += '.';
                    str += coeff.substr(-pad + offset, this._scale);
                }
            }
            else { // E-notation is needed
                if (sci) { // Scientific notation
                    str += coeff[offset]; // first character
                    if (coeffLen > 1) { // more to come
                        str += '.';
                        str += coeff.substr(offset + 1, coeffLen - 1);
                    }
                }
                else { // Engineering notation
                    let sig = (adjusted % 3);
                    if (sig < 0)
                        sig += 3; // [adjusted was negative]
                    adjusted -= sig; // now a multiple of 3
                    sig++;
                    if (this.signum() === 0) {
                        switch (sig) {
                            case 1:
                                str += '0'; // exponent is a multiple of three
                                break;
                            case 2:
                                str += '0.00';
                                adjusted += 3;
                                break;
                            case 3:
                                str += '0.0';
                                adjusted += 3;
                                break;
                            default:
                                throw new RangeError('Unexpected sig value ' + sig);
                        }
                    }
                    else if (sig >= coeffLen) { // significand all in integer
                        str += coeff.substr(offset, coeffLen);
                        // may need some zeros, too
                        for (let i = sig - coeffLen; i > 0; i--) {
                            str += '0';
                        }
                    }
                    else { // xx.xxE form
                        str += coeff.substr(offset, sig);
                        str += '.';
                        str += coeff.substr(offset + sig, coeffLen - sig);
                    }
                }
                if (adjusted !== 0) { // [!sci could have made 0]
                    str += 'E';
                    if (adjusted > 0) // force sign for positive
                        str += '+';
                    str += adjusted.toString();
                }
            }
            return str;
        }
        /**
         * Returns a string representation of this `BigDecimal`
         * without an exponent field.  For values with a positive scale,
         * the number of digits to the right of the decimal point is used
         * to indicate scale.  For values with a zero or negative scale,
         * the resulting string is generated as if the value were
         * converted to a numerically equal value with zero scale and as
         * if all the trailing zeros of the zero scale value were present
         * in the result.
         *
         * The entire string is prefixed by a minus sign character '-'
         * (<code>'&#92;u002D'</code>) if the unscaled value is less than
         * zero. No sign character is prefixed if the unscaled value is
         * zero or positive.
         *
         * Note that if the result of this method is passed to the
         * string constructor, only the
         * numerical value of this `BigDecimal` will necessarily be
         * recovered; the representation of the new `BigDecimal`
         * may have a different scale.  In particular, if this
         * `BigDecimal` has a negative scale, the string resulting
         * from this method will have a scale of zero when processed by
         * the string constructor.
         *
         * @return a string representation of this `BigDecimal`
         * without an exponent field.
         * @see {@link toString}
         * @see {@link toEngineeringString}
         */
        toPlainString() {
            if (this._scale === 0) {
                if (this.intCompact !== BigDecimal.INFLATED) {
                    return this.intCompact.toString();
                }
                else {
                    return this.intVal.toString();
                }
            }
            if (this._scale < 0) { // No decimal point
                if (this.signum() === 0) {
                    return '0';
                }
                const trailingZeros = this.checkScale(-this._scale);
                let buf = '';
                if (this.intCompact !== BigDecimal.INFLATED) {
                    buf += this.intCompact.toString();
                }
                else {
                    buf += this.intVal.toString();
                }
                for (let i = 0; i < trailingZeros; i++) {
                    buf += '0';
                }
                return buf;
            }
            let str;
            if (this.intCompact !== BigDecimal.INFLATED) {
                str = Math.abs(this.intCompact).toString();
            }
            else {
                str = BigDecimal.bigIntAbs(this.intVal).toString();
            }
            return BigDecimal.getValueString(this.signum(), str, this._scale);
        }
        /**
         * Returns a digit.digit string
         * @internal
         */
        static getValueString(signum, intString, scale) {
            /* Insert decimal point */
            let buf = '';
            const insertionPoint = intString.length - scale;
            if (insertionPoint === 0) { /* Point goes right before intVal */
                return (signum < 0 ? '-0.' : '0.') + intString;
            }
            else if (insertionPoint > 0) { /* Point goes inside intVal */
                buf = intString.slice(0, insertionPoint) + '.' + intString.slice(insertionPoint);
                if (signum < 0)
                    buf = '-' + buf;
            }
            else { /* We must insert zeros between point and intVal */
                buf += signum < 0 ? '-0.' : '0.';
                for (let i = 0; i < -insertionPoint; i++) {
                    buf += '0';
                }
                buf += intString;
            }
            return buf.toString();
        }
        /**
         * Lays out an absolute significand digit-string into a JS-style fixed or
         * exponential string (lowercase `e`, signed exponent, one digit before the
         * point). `adjusted` is the base-ten exponent of the leading digit
         * (`precision - 1 - scale`). Shared by {@link toExponential} and
         * {@link toPrecision}.
         * @internal
         */
        static layoutJsString(neg, digits, adjusted, useExp) {
            let body;
            if (useExp) {
                body = digits.length > 1 ? digits[0] + '.' + digits.slice(1) : digits;
                body += 'e' + (adjusted >= 0 ? '+' : '-') + Math.abs(adjusted);
            }
            else if (adjusted < 0) { // 0.00ddd form
                body = '0.' + '0'.repeat(-adjusted - 1) + digits;
            }
            else {
                const intLen = adjusted + 1;
                if (intLen >= digits.length) {
                    body = digits + '0'.repeat(intLen - digits.length);
                }
                else {
                    body = digits.slice(0, intLen) + '.' + digits.slice(intLen);
                }
            }
            return neg ? '-' + body : body;
        }
        /**
         * Returns a string with exactly `fractionDigits` digits after the decimal
         * point, never using exponent notation (mirrors `Number.prototype.toFixed`,
         * but exact). Rounding uses `roundingMode` (default `HALF_UP`).
         *
         * @param fractionDigits number of digits after the decimal point; a
         *        non-negative integer. Defaults to `0`.
         * @param roundingMode rounding mode to apply. Defaults to `RoundingMode.HALF_UP`.
         * @return a fixed-point string representation of this `BigDecimal`.
         * @throws RangeError if `fractionDigits` is not a non-negative integer.
         * @example
         * ```ts
         * Big('1234.56789').toFixed(2); // '1234.57'
         * Big('2.5').toFixed(0, RoundingMode.HALF_EVEN); // '2' — banker's rounding
         * Big('1').toFixed(3); // '1.000'
         * ```
         */
        toFixed(fractionDigits = 0, roundingMode = RoundingMode.HALF_UP) {
            if (!Number.isInteger(fractionDigits) || fractionDigits < 0) {
                throw new RangeError('fractionDigits must be a non-negative integer');
            }
            return this.setScale(fractionDigits, roundingMode).toPlainString();
        }
        /**
         * Returns this `BigDecimal` in JS exponential notation, e.g. `"1.2345e+3"`
         * (mirrors `Number.prototype.toExponential`, but exact). If `fractionDigits`
         * is given there are exactly that many digits after the point; if omitted, as
         * many digits as needed to represent the value uniquely are used. Rounding
         * uses `roundingMode` (default `HALF_UP`).
         *
         * @param fractionDigits number of digits after the decimal point; a
         *        non-negative integer. If omitted, minimal digits are used.
         * @param roundingMode rounding mode to apply. Defaults to `RoundingMode.HALF_UP`.
         * @return an exponential-notation string representation of this `BigDecimal`.
         * @throws RangeError if `fractionDigits` is given and is not a non-negative integer.
         */
        toExponential(fractionDigits, roundingMode = RoundingMode.HALF_UP) {
            if (fractionDigits !== undefined && (!Number.isInteger(fractionDigits) || fractionDigits < 0)) {
                throw new RangeError('fractionDigits must be a non-negative integer');
            }
            const neg = this.signum() < 0;
            let digits;
            let adjusted;
            if (this.signum() === 0) {
                digits = '0';
                adjusted = 0;
            }
            else if (fractionDigits === undefined) {
                const v = this.stripTrailingZeros();
                digits = BigDecimal.bigIntAbs(v.unscaledValue()).toString();
                adjusted = v.precision() - 1 - v.scale();
            }
            else {
                const v = this.round(new MathContext(fractionDigits + 1, roundingMode));
                digits = BigDecimal.bigIntAbs(v.unscaledValue()).toString();
                adjusted = v.precision() - 1 - v.scale();
            }
            if (fractionDigits !== undefined) { // pad/truncate to exactly fractionDigits+1 significant digits
                digits = digits.length >= fractionDigits + 1
                    ? digits.slice(0, fractionDigits + 1)
                    : digits + '0'.repeat(fractionDigits + 1 - digits.length);
            }
            return BigDecimal.layoutJsString(neg, digits, adjusted, true);
        }
        /**
         * Returns this `BigDecimal` rounded to `precision` significant digits, using
         * fixed or exponential notation as `Number.prototype.toPrecision` would
         * (exact rounding, no float error). If `precision` is omitted, this is
         * equivalent to {@link toString}. Rounding uses `roundingMode` (default
         * `HALF_UP`).
         *
         * @param precision number of significant digits; a positive integer. If
         *        omitted, {@link toString} is returned.
         * @param roundingMode rounding mode to apply. Defaults to `RoundingMode.HALF_UP`.
         * @return a string representation of this `BigDecimal` with `precision`
         *         significant digits.
         * @throws RangeError if `precision` is given and is not a positive integer.
         */
        toPrecision(precision, roundingMode = RoundingMode.HALF_UP) {
            if (precision === undefined)
                return this.toString();
            if (!Number.isInteger(precision) || precision < 1) {
                throw new RangeError('precision must be a positive integer');
            }
            const neg = this.signum() < 0;
            let digits;
            let adjusted;
            if (this.signum() === 0) {
                digits = '0';
                adjusted = 0;
            }
            else {
                const v = this.round(new MathContext(precision, roundingMode));
                digits = BigDecimal.bigIntAbs(v.unscaledValue()).toString();
                adjusted = v.precision() - 1 - v.scale();
            }
            digits = digits.length >= precision // pad/truncate to exactly `precision` significant digits
                ? digits.slice(0, precision)
                : digits + '0'.repeat(precision - digits.length);
            const useExp = adjusted < -6 || adjusted >= precision;
            return BigDecimal.layoutJsString(neg, digits, adjusted, useExp);
        }
        /**
         * Formats this `BigDecimal` for humans using the built-in
         * [`Intl.NumberFormat`](https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Intl/NumberFormat),
         * so grouping separators, decimal marks, currency and percent formatting all
         * follow the given locale. The value is passed to Intl as a string, so no
         * precision is lost on the integer part.
         *
         * By default every decimal place the value has is shown (Intl otherwise caps
         * at 3). When `options.style` is `'currency'` or `'percent'`, Intl's own
         * fraction-digit rules apply instead. Anything you set in `options` overrides
         * these defaults.
         *
         * Note: full-precision string formatting requires a modern runtime
         * (Node >= 20 or a current browser); older engines than the library's stated
         * floor may format the string as a float.
         *
         * Note: this method is display-oriented and is **lossy beyond 100 decimal places**.
         * ECMA-402 caps `maximumFractionDigits` at 100, so a value whose only significant
         * digits fall past the 100th decimal place formats as `'0'`. This is a platform
         * limit, not a rounding choice — use {@link toPlainString} or {@link toString}
         * when you need every digit.
         *
         * @param locales BCP 47 locale string(s), as accepted by `Intl.NumberFormat`.
         * @param options `Intl.NumberFormatOptions`; values here override the defaults above.
         * @return a locale-formatted string representation of this `BigDecimal`.
         * @example
         * ```ts
         * Big('1234.5').toFormat('en-US'); // '1,234.5'
         * Big('1234.5').toFormat('de-DE'); // '1.234,5'
         * Big('1234.5').toFormat('en-US', { style: 'currency', currency: 'USD' }); // '$1,234.50'
         * ```
         */
        toFormat(locales, options) {
            // Deliberately an explicit && guard, not optional chaining: that syntax is ES2020 and the
            // es2020 target emits it verbatim, which fails to parse on the Chrome 67 / Firefox 68
            // engines that the advertised BigInt floor promises support for.
            const style = options && options.style;
            const keepAll = style !== 'currency' && style !== 'percent';
            // ponytail: Intl caps maximumFractionDigits at 100; clamp — tiny display loss only beyond 100 dp.
            const defaults = keepAll
                ? { maximumFractionDigits: Math.min(Math.max(this.scale(), 0), 100) }
                : {};
            // eslint-disable-next-line @typescript-eslint/unbound-method -- ECMA-402 defines .format as a bound-function getter
            const format = new Intl.NumberFormat(locales, { ...defaults, ...options }).format;
            // Intl.NumberFormat.format accepts a string at runtime (full precision), but the
            // es2020 lib types only declare number | bigint — cast to the string overload we use.
            return format(this.toPlainString());
        }
        /**
         * Converts this `BigDecimal` to a `BigInt`.
         * Any fractional part of this will be discarded.  Note that this
         * conversion can lose information about the precision of the
         * `BigDecimal` value.
         *
         * To have an exception thrown if the conversion is inexact (in
         * other words if a nonzero fractional part is discarded), use the
         * {@link toBigIntExact} method.
         *
         * @return this `BigDecimal` converted to a `BigInt`.
         */
        toBigInt() {
            // force to an integer, quietly
            return this.setScale(0, RoundingMode.DOWN).inflated();
        }
        /**
         * Converts this `BigDecimal` to a `BigInt`,
         * checking for lost information.  An exception is thrown if this
         * `BigDecimal` has a nonzero fractional part.
         *
         * @return this `BigDecimal` converted to a `BigInt`.
         * @throws RangeError if `this` has a nonzero fractional part.
         */
        toBigIntExact() {
            // round to an integer, with Exception if decimal part non-0
            return this.setScale(0, RoundingMode.UNNECESSARY).inflated();
        }
        /**
         * Alias for {@link toBigInt} under the JDK name
         * `BigDecimal.toBigInteger()`, for drop-in familiarity when porting Java
         * code.
         *
         * @return this `BigDecimal` converted to a `BigInt`.
         * @see {@link toBigInt}
         */
        toBigInteger() {
            return this.toBigInt();
        }
        /**
         * Alias for {@link toBigIntExact} under the JDK name
         * `BigDecimal.toBigIntegerExact()`, for drop-in familiarity when porting
         * Java code.
         *
         * @return this `BigDecimal` converted to a `BigInt`.
         * @throws RangeError if `this` has a nonzero fractional part.
         * @see {@link toBigIntExact}
         */
        toBigIntegerExact() {
            return this.toBigIntExact();
        }
        /**
         * Called automatically by `JSON.stringify`, so a `BigDecimal` serialises to a decimal
         * string rather than to `{}`. Currently delegates to {@link toPlainString}.
         *
         * ```js
         * JSON.stringify({ price: Big('19.99') }); // '{"price":"19.99"}'
         * ```
         *
         * It serialises as a JSON **string**, not a JSON number: routing through a `number`
         * would reintroduce the binary floating-point error this library exists to avoid. Read
         * it back with `Big(value)`.
         *
         * Two caveats, both consequences of the plain (exponent-free) notation:
         *
         * - A large positive exponent expands enormously. `Big('1E+100000')` serialises to
         *   100,001 characters where {@link toString} emits nine.
         * - Scale is not preserved through a round-trip in every case. A negative-scale value
         *   reparses with scale zero, so `Big(JSON.parse(...))` may not {@link equals} the
         *   original even though it {@link sameValue | compares equal}.
         *
         * **This will change in 2.0** to delegate to {@link toString}, which avoids the
         * expansion above and round-trips reliably. Only values whose `toString` selects
         * exponent notation are affected. If you need today's output regardless of version,
         * serialise explicitly with `toPlainString()` rather than relying on this method.
         *
         * @returns this value in plain notation, never exponent notation.
         * @see {@link toPlainString}
         * @see {@link toString}
         */
        toJSON() {
            return this.toPlainString();
        }
        // #endregion
        // #region Low-level division & normalized-compare helpers
        /**
         * Divides `BigInt` value by number value and
         * do rounding based on the passed in roundingMode.
         * @internal
         */
        static divideAndRound5(bdividend, tenPow, roundingMode) {
            // Divisor is 10^tenPow (< 10^16): use the cached bigint power instead
            // of constructing BigInt(divisor) on every call.
            const ldivisor = BigDecimal.TEN_POWERS_TABLE[tenPow];
            const bdivisor = BigDecimal.bigTenToThe(tenPow);
            const dividendNegative = bdividend < BigDecimal.zeroBigInt;
            if (dividendNegative)
                bdividend = -bdividend;
            let mq = bdividend / bdivisor;
            if (roundingMode !== RoundingMode.DOWN) {
                let r;
                const bDividendNumber = Number(bdividend);
                if (Number.isSafeInteger(bDividendNumber)) {
                    r = bDividendNumber % ldivisor;
                }
                else {
                    r = Number(bdividend % bdivisor);
                }
                if (r !== 0) {
                    const qsign = dividendNegative ? -1 : 1;
                    if (BigDecimal.needIncrement3(ldivisor, roundingMode, qsign, mq, r)) {
                        mq += BigDecimal.oneBigInt;
                    }
                }
            }
            return dividendNegative ? -mq : mq;
        }
        /**
         * Divides `BigInt` value by `BigInt` value and
         * do rounding based on the passed in roundingMode.
         * @internal
         */
        static divideAndRound6(bdividend, bdivisor, roundingMode) {
            const bdividendSignum = BigDecimal.bigIntSignum(bdividend);
            const bdivisorSignum = BigDecimal.bigIntSignum(bdivisor);
            if (bdividend < BigDecimal.zeroBigInt)
                bdividend = -bdividend;
            if (bdivisor < BigDecimal.zeroBigInt)
                bdivisor = -bdivisor;
            let mq = bdividend / bdivisor;
            const mr = bdividend % bdivisor;
            const isRemainderZero = mr === BigDecimal.zeroBigInt; // record remainder is zero or not
            const qsign = (bdividendSignum !== bdivisorSignum) ? -1 : 1; // quotient sign
            if (!isRemainderZero) {
                if (BigDecimal.needIncrement2(bdivisor, roundingMode, qsign, mq, mr)) {
                    mq += BigDecimal.oneBigInt;
                }
            }
            return mq * BigInt(qsign);
        }
        /**
         * Returns a `BigDecimal` whose value is `(xs /
         * ys)`, with rounding according to the context settings.
         *
         * Fast path - used only when (xscale <= yscale && yscale < 15
         * && mc.presision<15)
         * @internal
         */
        static divideSmallFastPath(xs, xscale, ys, yscale, preferredScale, mc) {
            const mcp = mc.precision;
            const roundingMode = mc.roundingMode;
            const xraise = yscale - xscale; // xraise >=0
            const scaledX = (xraise === 0) ? xs : BigDecimal.integerMultiplyPowerTen(xs, xraise); // can't overflow here!
            let quotient;
            const cmp = BigDecimal.integerCompareMagnitude(scaledX, ys);
            if (cmp > 0) { // satisfy constraint (b)
                yscale -= 1; // [that is, divisor *= 10]
                const scl = BigDecimal.checkScaleNonZero(preferredScale + yscale - xscale + mcp);
                if (BigDecimal.checkScaleNonZero(mcp + yscale - xscale) > 0) {
                    const raise = BigDecimal.checkScaleNonZero(mcp + yscale - xscale);
                    const scaledXs = BigDecimal.integerMultiplyPowerTen(xs, raise);
                    if (scaledXs === BigDecimal.INFLATED) {
                        quotient = null;
                        if ((mcp - 1) >= 0 && (mcp - 1) < BigDecimal.TEN_POWERS_TABLE.length) {
                            quotient = BigDecimal.divideAndRound4(BigInt(BigDecimal.TEN_POWERS_TABLE[mcp - 1]) * BigInt(scaledX), ys, scl, roundingMode, BigDecimal.checkScaleNonZero(preferredScale));
                        }
                        if (quotient === null) {
                            const rb = BigDecimal.bigMultiplyPowerTen2(scaledX, mcp - 1);
                            quotient = BigDecimal.divideAndRound4(rb, ys, scl, roundingMode, BigDecimal.checkScaleNonZero(preferredScale));
                        }
                    }
                    else {
                        quotient = BigDecimal.divideAndRound2(scaledXs, ys, scl, roundingMode, BigDecimal.checkScaleNonZero(preferredScale));
                    }
                }
                else {
                    const newScale = BigDecimal.checkScaleNonZero(xscale - mcp);
                    if (newScale === yscale) {
                        quotient = BigDecimal.divideAndRound2(xs, ys, scl, roundingMode, BigDecimal.checkScaleNonZero(preferredScale));
                    }
                    else {
                        const raise = BigDecimal.checkScaleNonZero(newScale - yscale);
                        const scaledYs = BigDecimal.integerMultiplyPowerTen(ys, raise);
                        if (scaledYs === BigDecimal.INFLATED) {
                            const rb = BigDecimal.bigMultiplyPowerTen2(ys, raise);
                            quotient = BigDecimal.divideAndRound3(BigInt(xs), rb, scl, roundingMode, BigDecimal.checkScaleNonZero(preferredScale));
                        }
                        else {
                            quotient = BigDecimal.divideAndRound2(xs, scaledYs, scl, roundingMode, BigDecimal.checkScaleNonZero(preferredScale));
                        }
                    }
                }
            }
            else {
                // abs(scaledX) <= abs(ys)
                // result is "scaledX * 10^msp / ys"
                const scl = BigDecimal.checkScaleNonZero(preferredScale + yscale - xscale + mcp);
                if (cmp === 0) {
                    // abs(scaleX)== abs(ys) => result will be scaled 10^mcp + correct sign
                    quotient = BigDecimal.roundedTenPower(((scaledX < 0) === (ys < 0)) ? 1 : -1, mcp, scl, BigDecimal.checkScaleNonZero(preferredScale));
                }
                else {
                    // abs(scaledX) < abs(ys)
                    const scaledXs = BigDecimal.integerMultiplyPowerTen(scaledX, mcp);
                    if (scaledXs === BigDecimal.INFLATED) {
                        quotient = null;
                        if (mcp < BigDecimal.TEN_POWERS_TABLE.length) {
                            quotient = BigDecimal.divideAndRound4(BigInt(BigDecimal.TEN_POWERS_TABLE[mcp]) * BigInt(scaledX), ys, scl, roundingMode, BigDecimal.checkScaleNonZero(preferredScale));
                        }
                        if (quotient === null) {
                            const rb = BigDecimal.bigMultiplyPowerTen2(scaledX, mcp);
                            quotient = BigDecimal.divideAndRound4(rb, ys, scl, roundingMode, BigDecimal.checkScaleNonZero(preferredScale));
                        }
                    }
                    else {
                        quotient = BigDecimal.divideAndRound2(scaledXs, ys, scl, roundingMode, BigDecimal.checkScaleNonZero(preferredScale));
                    }
                }
            }
            // doRound, here, only affects 1000000000 case.
            return BigDecimal.doRound(quotient, mc);
        }
        /**
         * calculate divideAndRound for ldividend*10^raise / divisor
         * when abs(dividend)==abs(divisor);
         * @internal
         */
        static roundedTenPower(qsign, raise, scale, preferredScale) {
            if (scale > preferredScale) {
                const diff = scale - preferredScale;
                if (diff < raise) {
                    return BigDecimal.scaledTenPow(raise - diff, qsign, preferredScale);
                }
                else {
                    return BigDecimal.fromInteger3(qsign, scale - raise);
                }
            }
            else {
                return BigDecimal.scaledTenPow(raise, qsign, scale);
            }
        }
        /** @internal */
        static scaledTenPow(n, sign, scale) {
            if (n < BigDecimal.TEN_POWERS_TABLE.length)
                return BigDecimal.fromInteger3(sign * BigDecimal.TEN_POWERS_TABLE[n], scale);
            else {
                let unscaledVal = BigDecimal.bigTenToThe(n);
                if (sign === -1) {
                    unscaledVal = -unscaledVal;
                }
                return new BigDecimal(unscaledVal, BigDecimal.INFLATED, scale, n + 1);
            }
        }
        /**
         * Compare Normalize dividend & divisor so that both fall into [0.1, 0.999...]
         * @internal
         */
        static compareMagnitudeNormalized(xs, xscale, ys, yscale) {
            const sdiff = xscale - yscale;
            if (sdiff !== 0) {
                if (sdiff < 0) {
                    xs = BigDecimal.integerMultiplyPowerTen(xs, -sdiff);
                }
                else {
                    ys = BigDecimal.integerMultiplyPowerTen(ys, sdiff);
                }
            }
            if (xs !== BigDecimal.INFLATED)
                return (ys !== BigDecimal.INFLATED) ? BigDecimal.integerCompareMagnitude(xs, ys) : -1;
            else
                return 1;
        }
        /**
         * Compare Normalize dividend & divisor so that both fall into [0.1, 0.999...]
         * @internal
         */
        static compareMagnitudeNormalized2(xs, xscale, ys, yscale) {
            if (xs === 0)
                return -1;
            const sdiff = xscale - yscale;
            if (sdiff < 0) {
                if (BigDecimal.integerMultiplyPowerTen(xs, -sdiff) === BigDecimal.INFLATED) {
                    return BigDecimal.bigIntCompareMagnitude(BigDecimal.bigMultiplyPowerTen2(xs, -sdiff), ys);
                }
            }
            return -1;
        }
        /**
         * Compare Normalize dividend & divisor so that both fall into [0.1, 0.999...]
         * @internal
         */
        static compareMagnitudeNormalized3(xs, xscale, ys, yscale) {
            const sdiff = xscale - yscale;
            if (sdiff < 0) {
                return BigDecimal.bigIntCompareMagnitude(BigDecimal.bigMultiplyPowerTen3(xs, -sdiff), ys);
            }
            else { // sdiff >= 0
                return BigDecimal.bigIntCompareMagnitude(xs, BigDecimal.bigMultiplyPowerTen3(ys, sdiff));
            }
        }
        /** @internal */
        static divide7(dividend, dividendScale, divisor, divisorScale, scale, roundingMode) {
            if (BigDecimal.checkScale2(dividend, scale + divisorScale) > dividendScale) {
                const newScale = scale + divisorScale;
                const raise = newScale - dividendScale;
                if (raise < BigDecimal.TEN_POWERS_TABLE.length) {
                    let xs = dividend;
                    if ((xs = BigDecimal.integerMultiplyPowerTen(xs, raise)) !== BigDecimal.INFLATED) {
                        return BigDecimal.divideAndRound2(xs, divisor, scale, roundingMode, scale);
                    }
                }
                const scaledDividend = BigDecimal.bigMultiplyPowerTen2(dividend, raise);
                return BigDecimal.divideAndRound4(scaledDividend, divisor, scale, roundingMode, scale);
            }
            else {
                const newScale = BigDecimal.checkScale2(divisor, dividendScale - scale);
                const raise = newScale - divisorScale;
                if (raise < BigDecimal.TEN_POWERS_TABLE.length) {
                    let ys = divisor;
                    if ((ys = BigDecimal.integerMultiplyPowerTen(ys, raise)) !== BigDecimal.INFLATED) {
                        return BigDecimal.divideAndRound2(dividend, ys, scale, roundingMode, scale);
                    }
                }
                const scaledDivisor = BigDecimal.bigMultiplyPowerTen2(divisor, raise);
                return BigDecimal.divideAndRound3(BigInt(dividend), scaledDivisor, scale, roundingMode, scale);
            }
        }
        /** @internal */
        static divide8(dividend, dividendScale, divisor, divisorScale, scale, roundingMode) {
            if (BigDecimal.checkScale2(dividend, scale + divisorScale) > dividendScale) {
                const newScale = scale + divisorScale;
                const raise = newScale - dividendScale;
                const scaledDividend = BigDecimal.bigMultiplyPowerTen2(dividend, raise);
                return BigDecimal.divideAndRound3(scaledDividend, divisor, scale, roundingMode, scale);
            }
            else {
                const newScale = BigDecimal.checkScale3(divisor, dividendScale - scale);
                const raise = newScale - divisorScale;
                const scaledDivisor = BigDecimal.bigMultiplyPowerTen3(divisor, raise);
                return BigDecimal.divideAndRound3(BigInt(dividend), scaledDivisor, scale, roundingMode, scale);
            }
        }
        /** @internal */
        static divide9(dividend, dividendScale, divisor, divisorScale, scale, roundingMode) {
            if (BigDecimal.checkScale3(dividend, scale + divisorScale) > dividendScale) {
                const newScale = scale + divisorScale;
                const raise = newScale - dividendScale;
                const scaledDividend = BigDecimal.bigMultiplyPowerTen3(dividend, raise);
                return BigDecimal.divideAndRound4(scaledDividend, divisor, scale, roundingMode, scale);
            }
            else {
                const newScale = BigDecimal.checkScale2(divisor, dividendScale - scale);
                const raise = newScale - divisorScale;
                if (raise < BigDecimal.TEN_POWERS_TABLE.length) {
                    let ys = divisor;
                    if ((ys = BigDecimal.integerMultiplyPowerTen(ys, raise)) !== BigDecimal.INFLATED) {
                        return BigDecimal.divideAndRound4(dividend, ys, scale, roundingMode, scale);
                    }
                }
                const scaledDivisor = BigDecimal.bigMultiplyPowerTen2(divisor, raise);
                return BigDecimal.divideAndRound3(dividend, scaledDivisor, scale, roundingMode, scale);
            }
        }
        /** @internal */
        static divide10(dividend, dividendScale, divisor, divisorScale, scale, roundingMode) {
            if (BigDecimal.checkScale3(dividend, scale + divisorScale) > dividendScale) {
                const newScale = scale + divisorScale;
                const raise = newScale - dividendScale;
                const scaledDividend = BigDecimal.bigMultiplyPowerTen3(dividend, raise);
                return BigDecimal.divideAndRound3(scaledDividend, divisor, scale, roundingMode, scale);
            }
            else {
                const newScale = BigDecimal.checkScale3(divisor, dividendScale - scale);
                const raise = newScale - divisorScale;
                const scaledDivisor = BigDecimal.bigMultiplyPowerTen3(divisor, raise);
                return BigDecimal.divideAndRound3(dividend, scaledDivisor, scale, roundingMode, scale);
            }
        }
    }
    // #region Fields, constants & static tables
    /** @internal */
    BigDecimal.zeroBigInt = BigInt(0);
    /** @internal */
    BigDecimal.oneBigInt = BigInt(1);
    /** @internal */
    BigDecimal.twoBigInt = BigInt(2);
    /** @internal */
    BigDecimal.tenBigInt = BigInt(10);
    /** Java Long.MIN_VALUE, the lower bound of {@link longValueExact}. @internal */
    BigDecimal.longMinValue = BigInt('-9223372036854775808');
    /** Java Long.MAX_VALUE, the upper bound of {@link longValueExact}. @internal */
    BigDecimal.longMaxValue = BigInt('9223372036854775807');
    /**
     * Sentinel value for {@link intCompact} indicating the
     * significand information is only available from intVal.
     * @internal
     */
    BigDecimal.INFLATED = Number.MIN_SAFE_INTEGER;
    /** @internal */
    BigDecimal.INFLATED_BIGINT = BigInt(BigDecimal.INFLATED);
    /**
     * Cross-build brand. Registered in the global symbol registry so that separately compiled
     * bundles (CJS vs ESM) agree on it, letting {@link equals} recognise a BigDecimal that fails
     * `instanceof`. Installed on the prototype below, so instances carry no extra property.
     * @internal
     */
    BigDecimal.BRAND = Symbol.for('bigdecimal.js.BigDecimal');
    /** @internal */
    BigDecimal.MAX_INT_VALUE = 2147483647;
    /** @internal */
    BigDecimal.MIN_INT_VALUE = -2147483648;
    /** @internal */
    BigDecimal.MAX_COMPACT_DIGITS = 15;
    /** @internal */
    BigDecimal.ZERO_THROUGH_TEN = [
        new BigDecimal(BigDecimal.zeroBigInt, 0, 0, 1),
        new BigDecimal(BigDecimal.oneBigInt, 1, 0, 1),
        new BigDecimal(BigDecimal.twoBigInt, 2, 0, 1),
        new BigDecimal(BigInt(3), 3, 0, 1),
        new BigDecimal(BigInt(4), 4, 0, 1),
        new BigDecimal(BigInt(5), 5, 0, 1),
        new BigDecimal(BigInt(6), 6, 0, 1),
        new BigDecimal(BigInt(7), 7, 0, 1),
        new BigDecimal(BigInt(8), 8, 0, 1),
        new BigDecimal(BigInt(9), 9, 0, 1),
        new BigDecimal(BigDecimal.tenBigInt, 10, 0, 2),
    ];
    /** @internal */
    BigDecimal.ZERO = BigDecimal.ZERO_THROUGH_TEN[0];
    /** @internal */
    BigDecimal.ONE = BigDecimal.ZERO_THROUGH_TEN[1];
    /** @internal */
    BigDecimal.ZERO_SCALED_BY = [
        BigDecimal.ZERO_THROUGH_TEN[0],
        new BigDecimal(BigDecimal.zeroBigInt, 0, 1, 1),
        new BigDecimal(BigDecimal.zeroBigInt, 0, 2, 1),
        new BigDecimal(BigDecimal.zeroBigInt, 0, 3, 1),
        new BigDecimal(BigDecimal.zeroBigInt, 0, 4, 1),
        new BigDecimal(BigDecimal.zeroBigInt, 0, 5, 1),
        new BigDecimal(BigDecimal.zeroBigInt, 0, 6, 1),
        new BigDecimal(BigDecimal.zeroBigInt, 0, 7, 1),
        new BigDecimal(BigDecimal.zeroBigInt, 0, 8, 1),
        new BigDecimal(BigDecimal.zeroBigInt, 0, 9, 1),
        new BigDecimal(BigDecimal.zeroBigInt, 0, 10, 1),
        new BigDecimal(BigDecimal.zeroBigInt, 0, 11, 1),
        new BigDecimal(BigDecimal.zeroBigInt, 0, 12, 1),
        new BigDecimal(BigDecimal.zeroBigInt, 0, 13, 1),
        new BigDecimal(BigDecimal.zeroBigInt, 0, 14, 1),
        new BigDecimal(BigDecimal.zeroBigInt, 0, 15, 1),
    ];
    /** @internal */
    BigDecimal.TEN_POWERS_TABLE = [
        1,
        10,
        100,
        1000,
        10000,
        100000,
        1000000,
        10000000,
        100000000,
        1000000000,
        10000000000,
        100000000000,
        1000000000000,
        10000000000000,
        100000000000000,
        1000000000000000,
    ];
    /**
     * Cache of `BigInt` powers of ten, expanded on demand by {@link bigTenToThe}.
     * @internal
     */
    BigDecimal.BIG_TEN_POWERS_TABLE = [BigDecimal.oneBigInt, BigDecimal.tenBigInt];
    /**
     * Largest exponent cached in {@link BIG_TEN_POWERS_TABLE}, to bound memory use.
     * @internal
     */
    BigDecimal.BIG_TEN_POWERS_TABLE_MAX = 1024;
    /** @internal */
    BigDecimal.HALF_NUMBER_MAX_VALUE = Number.MAX_SAFE_INTEGER / 2;
    /** @internal */
    BigDecimal.HALF_NUMBER_MIN_VALUE = Number.MIN_SAFE_INTEGER / 2;
    /** @internal */
    BigDecimal.ONE_TENTH = BigDecimal.fromInteger3(1, 1);
    /** @internal */
    BigDecimal.ONE_HALF = BigDecimal.fromInteger3(5, 1);
    /** @internal */
    BigDecimal.NUMBER_10_POW = [
        1e0, 1e1, 1e2, 1e3, 1e4, 1e5,
        1e6, 1e7, 1e8, 1e9, 1e10, 1e11,
        1e12, 1e13, 1e14, 1e15
    ];
    /** @internal */
    BigDecimal.THRESHOLDS_TABLE = [
        Number.MAX_SAFE_INTEGER,
        Number.MAX_SAFE_INTEGER / 10,
        Number.MAX_SAFE_INTEGER / 100,
        Number.MAX_SAFE_INTEGER / 1000,
        Number.MAX_SAFE_INTEGER / 10000,
        Number.MAX_SAFE_INTEGER / 100000,
        Number.MAX_SAFE_INTEGER / 1000000,
        Number.MAX_SAFE_INTEGER / 10000000,
        Number.MAX_SAFE_INTEGER / 100000000,
        Number.MAX_SAFE_INTEGER / 1000000000,
        Number.MAX_SAFE_INTEGER / 10000000000,
        Number.MAX_SAFE_INTEGER / 100000000000,
        Number.MAX_SAFE_INTEGER / 1000000000000,
        Number.MAX_SAFE_INTEGER / 10000000000000,
        Number.MAX_SAFE_INTEGER / 100000000000000,
        Number.MAX_SAFE_INTEGER / 1000000000000000,
    ];
    /** @internal */
    BigDecimal.DIGIT_TENS = [
        '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
        '1', '1', '1', '1', '1', '1', '1', '1', '1', '1',
        '2', '2', '2', '2', '2', '2', '2', '2', '2', '2',
        '3', '3', '3', '3', '3', '3', '3', '3', '3', '3',
        '4', '4', '4', '4', '4', '4', '4', '4', '4', '4',
        '5', '5', '5', '5', '5', '5', '5', '5', '5', '5',
        '6', '6', '6', '6', '6', '6', '6', '6', '6', '6',
        '7', '7', '7', '7', '7', '7', '7', '7', '7', '7',
        '8', '8', '8', '8', '8', '8', '8', '8', '8', '8',
        '9', '9', '9', '9', '9', '9', '9', '9', '9', '9',
    ];
    /** @internal */
    BigDecimal.DIGIT_ONES = [
        '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
        '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
        '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
        '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
        '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
        '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
        '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
        '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
        '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
        '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    ];
    /** @internal */
    BigDecimal.LOG10_2 = 0.3010299956639812; // Math.log10(2)
    /**
     * Constructor function for {@link BigDecimal}. Can be invoked with new or without new.
     *
     * The values passed must match one of Java BigDecimal's constructors, so the valid usages of this function is listed below:
     * ```javascript
     * Big(123n); // bigint, 123
     * Big(123n, 3); // bigint and scale, 0.123
     * Big(123n, 3, MC(2, RoundingMode.HALF_UP)); // bigint, scale and mc, 0.12
     * Big(aBigDecimal) // Copies the BigDecimal passed.
     * Big(aBigDecimal, undefined, MC(2)) // Copy rounded per the MathContext. Giving a scale throws.
     * Big(123n, undefined, MC(2, RoundingMode.HALF_UP)); // bigint and mc, 1.2E+2
     * Big('1.13e12'); // string, 1.13E+12
     * Big('1.11e11', undefined, MC(2, RoundingMode.HALF_UP)); // string and mc, 1.1E+11
     * Big(10000); // number, 10000
     * Big(123, 5); // integer and scale, 0.00123
     * Big(1.1233, undefined, MC(2, RoundingMode.HALF_UP)); // number and scale, 1.1
     * ```
     *
     * Sample Usage:
     *```javascript
     * // Single unified constructor for multiple values
     * const { Big } = require('bigdecimal.js');
     *
     * // Construct from a string and clone it
     * const x = Big('1.1111111111111111111111');
     * const y = new Big(x); // you can also use 'new'
     *
     * const z = x.add(y);
     * console.log(z.toString()); // 2.2222222222222222222222
     *
     * // You can also construct from a number or BigInt:
     * const u = Big(1.1);
     * const v = Big(2n);
     *
     * console.log(u.toString()); // 1.1
     * console.log(v.toString()); // 2
     * ```
     *
     * @param n Any value to build a BigDecimal from. Types other than `Number` (as safe integer), `BigInt` and `BigDecimal`
     * will be internally converted to string and parsed.
     * @param scale Scale to use, by default 0.
     * @param mc MathContext object which allows you to set precision and rounding mode.
     * @throws RangeError on following situations:
     * * If value is a number:
     *     * Value is not in the range `[-Number.MAX_VALUE, Number.MAX_VALUE]`
     *     * Both a scale and a math context is provided. You can only give one of scale and math context.
     *       Passing `undefined` is same as omitting an argument.
     *     * If value is a double and scale is given.
     * * If value is not a `safe integer`, a `BigInt` or a `BigDecimal`, it will be converted to string.
     *   An error will be thrown if the string format is invalid.
     * * If value is not a `BigInt` or `number`, and scale is given.
     */
    const Big = function _Big(n, scale, mc) {
        return BigDecimal.fromValue(n, scale, mc);
    };
    /**
     * Constructor function for {@link MathContext}. Can be invoked with new or without new.
     *
     * Sample Usage:
     * ```javascript
     * const { Big, MC, RoundingMode } = require('bigdecimal.js');
     *
     * const x = Big('1');
     * const y = Big('3');
     *
     * const res1 = x.divideWithMathContext(y, new MC(3));
     * console.log(res1.toString()); // 0.333
     *
     * // You can also use without `new` operator
     * const res2 = x.divideWithMathContext(y, MC(3, RoundingMode.UP));
     * console.log(res2.toString()); // 0.334
     *
     * try {
     *     x.divide(y);
     *     // throws since full precision is requested but it is not possible
     * } catch (e) {
     *     console.log(e); // RangeError: Non-terminating decimal expansion; no exact representable decimal result.
     * }
     * ```
     *
     * @param precision Precision value
     * @param roundingMode Optional rounding Mode. By default RoundingMode.HALF_UP.
     */
    const MC = function _MC(precision, roundingMode) {
        return new MathContext(precision, roundingMode);
    };
    // Install the cross-build brand on the prototype rather than on each instance, so recognising a
    // foreign BigDecimal in equals() costs nothing per allocation. See BigDecimal.BRAND.
    BigDecimal.prototype[BigDecimal.BRAND] = true;
    // Freeze the MathContext constructor so its shared constants cannot be reassigned. `readonly`
    // is a compile-time annotation only; without this, `MathContext.UNLIMITED = {precision: 1.5}`
    // reintroduces a fractional precision and with it the non-terminating rounding loop.
    Object.freeze(MathContext);

    /**
     * BigDecimal helpers for deep zoom (bigdecimal.js).
     * Floating-point style: round to significant digits with half-even.
     */

    function rounding(digits) {
      return MC(Math.max(2, digits | 0), RoundingMode.HALF_EVEN);
    }

    /**
     * Digits for half-view size hx: ceil(-log10(hx)) + 8
     * Extra guard helps long orbits near minibrots (scale 1e-14 → 22 digits).
     */
    function digitsForScale(hx) {
      const s = Math.abs(Number(hx.toString ? hx.toString() : hx));
      if (!(s > 0) || !Number.isFinite(s)) return 64;
      return Math.max(2, Math.ceil(-Math.log10(s)) + 8);
    }

    const BD0 = Big(0);
    const BD1 = Big(1);
    const BD2 = Big(2);

    function bd(v) {
      if (v instanceof BigDecimal) return v;
      return Big(v);
    }

    function add(a, b, r) {
      return a.add(b, r);
    }

    function sub(a, b, r) {
      return a.subtract(b, r);
    }

    function mul(a, b, r) {
      return a.multiply(b, r);
    }

    function div(a, b, r) {
      return a.divideWithMathContext(b, r);
    }

    function cmp(a, b) {
      return a.compareTo(b);
    }

    function toNumber(a) {
      try {
        const n = a.numberValue();
        return Number.isFinite(n) ? n : (cmp(a, BD0) < 0 ? -Infinity : Infinity);
      } catch {
        return cmp(a, BD0) < 0 ? -Infinity : Infinity;
      }
    }

    /** Complex number with BigDecimal components. */
    function C(x, y = BD0) {
      return { x: bd(x), y: bd(y) };
    }

    /**
     * High-precision Mandelbrot reference orbit (BigDecimal / BigInt → float storage).
     *
     * orbit[0] = Z_1 = C (not Z_0 = 0).
     *   Z_0 = 0,  Z_{m+1} = Z_m^2 + C
     *
     * GPU packing is double-single vec4 per sample: (x_hi, y_hi, x_lo, y_lo).
     * Optional Dx/Dy (dZ/dC) only when opts.derivatives === true.
     *
     * Default path uses binary fixed-point BigInt (≈ digits·log2(10) bits, half-even)
     * — much faster for long orbits (L3/L4) without changing iteration count or BLA ε.
     */

    const LOG2_10 = Math.log2(10); // ≈ 3.321928

    /** 10^n as BigInt (n ≥ 0). */
    function pow10(n) {
      return 10n ** BigInt(n);
    }

    /**
     * Convert BigDecimal (or numeric) to decimal fixed-point bigint: value ≈ k / 10^digits.
     * Uses unscaledValue/scale when available; falls back to plain string parse.
     */
    function toDecFixed(v, digits) {
      const x = bd(v);
      try {
        const u = x.unscaledValue();
        const s = x.scale();
        const mant = typeof u === 'bigint' ? u : BigInt(u.toString());
        const shift = digits - (s | 0);
        if (shift === 0) return mant;
        if (shift > 0) return mant * pow10(shift);
        const div = pow10(-shift);
        const q = mant / div;
        const r = mant % div;
        const ad = r < 0n ? -r : r;
        const half = div / 2n;
        if (ad > half) return r < 0n ? q - 1n : q + 1n;
        if (ad < half) return q;
        return (q & 1n) === 0n ? q : (r < 0n ? q - 1n : q + 1n);
      } catch {
        /* fall through */
      }
      return decStringToFixed(x.toString(), digits);
    }

    function decStringToFixed(str, digits) {
      str = String(str).trim().replace(/^\+/, '');
      let sign = 1n;
      if (str.startsWith('-')) {
        sign = -1n;
        str = str.slice(1);
      }
      let exp = 0;
      const em = str.match(/e([+-]?\d+)$/i);
      if (em) {
        exp = parseInt(em[1], 10);
        str = str.slice(0, em.index);
      }
      const parts = str.split('.');
      const ip = parts[0] || '0';
      let fp = parts[1] || '';
      let mant = BigInt(ip + fp || '0');
      let e = exp - fp.length;
      const pow = e + digits;
      if (pow >= 0) mant *= pow10(pow);
      else {
        const div = pow10(-pow);
        const q = mant / div;
        const r = mant % div;
        if (r * 2n > div) mant = q + 1n;
        else if (r * 2n < div) mant = q;
        else mant = (q & 1n) === 0n ? q : q + 1n;
      }
      return sign * mant;
    }

    /** Decimal fixed → binary fixed: round(k / 10^digits · 2^bits). */
    function decToBinFixed(k, digits, bits) {
      const ONE = 1n << BigInt(bits);
      const base = pow10(digits);
      const p = k * ONE;
      let q = p / base;
      let r = p % base;
      if (r < 0n) {
        const half = base / 2n;
        if (r <= -half) q -= 1n;
        else if (r === -half && (q & 1n) !== 0n) q -= 1n;
      } else {
        const half = base / 2n;
        if (r > half) q += 1n;
        else if (r === half && (q & 1n) !== 0n) q += 1n;
      }
      return q;
    }

    /** (a·b) >> bits with round-half-even (magnitude-symmetric). */
    function mulBin(a, b, bits, half, mask) {
      const p = a * b;
      const neg = p < 0n;
      const ap = neg ? -p : p;
      let q = ap >> bits;
      const r = ap & mask;
      if (r > half) q += 1n;
      else if (r === half && (q & 1n) !== 0n) q += 1n;
      return neg ? -q : q;
    }

    /** Bit length of a positive bigint. */
    function bitLength(n) {
      let bits = 0;
      let x = n;
      while (x > 0xffffffffn) {
        x >>= 32n;
        bits += 32;
      }
      bits += 32 - Math.clz32(Number(x));
      return bits;
    }

    /**
     * Binary fixed → f64. Keep ~53 significant bits (magnitude-adaptive) so
     * tiny components (e.g. Cy ~ 1e-26 at deep zoom) are not truncated to 0.
     * Fast path when |k| ≥ 2^(bits-40) (|Z| ≳ 2^-40): fixed shift, no bitLength.
     */
    function binToNumber(k, bits, fastDrop, fastScale, fastMin) {
      if (k === 0n) return 0;
      const neg = k < 0n;
      const mag = neg ? -k : k;
      if (mag >= fastMin) {
        const v = Number(fastDrop === 0n ? mag : mag >> fastDrop) * fastScale;
        return neg ? -v : v;
      }
      const bl = bitLength(mag);
      const drop = bl > 53 ? bl - 53 : 0;
      const sig = drop > 0 ? mag >> BigInt(drop) : mag;
      const v = Number(sig) * 2 ** (drop - bits);
      return neg ? -v : v;
    }

    /**
     * @param {import('./bd.js').BigDecimal|string|number} Cx
     * @param {import('./bd.js').BigDecimal|string|number} Cy
     * @param {number} maxIters
     * @param {{ escapeR2?: number, digits?: number, scale?: any, derivatives?: boolean }} [opts]
     */
    function computeReference(Cx, Cy, maxIters, opts = {}) {
      const escapeR2 = opts.escapeR2 ?? 65536; // |Z| > 256
      const digits = opts.digits ?? digitsForScale(opts.scale ?? BD1);
      const wantDeriv = opts.derivatives === true;

      if (!wantDeriv) {
        return computeReferenceFixed(Cx, Cy, maxIters, digits, escapeR2);
      }
      return computeReferenceBD(Cx, Cy, maxIters, digits, escapeR2, true);
    }

    /** Fast binary fixed-point BigInt orbit (no derivatives). */
    function computeReferenceFixed(Cx, Cy, maxIters, digits, escapeR2) {
      // Same significant precision as decimal digits, plus a few guard bits.
      const bits = Math.ceil(digits * LOG2_10) + 8;
      const B = BigInt(bits);
      const half = 1n << (B - 1n);
      const mask = (1n << B) - 1n;
      // Fast |Z|≳2^-40 path: fixed right-shift (skips bitLength).
      const fastDrop = bits > 53 ? BigInt(bits - 53) : 0n;
      const fastScale = bits > 53 ? 2 ** -53 : 2 ** -bits;
      const fastMin = 1n << BigInt(Math.max(0, bits - 40));

      const Cx0 = decToBinFixed(toDecFixed(Cx, digits), digits, bits);
      const Cy0 = decToBinFixed(toDecFixed(Cy, digits), digits, bits);
      let Zx = Cx0;
      let Zy = Cy0;

      const Zxa = new Float64Array(maxIters);
      const Zya = new Float64Array(maxIters);

      let M = maxIters;
      let nMax = maxIters;
      const POST_BAILOUT = 10;

      for (let i = 0; i < nMax; i++) {
        const zx = binToNumber(Zx, bits, fastDrop, fastScale, fastMin);
        const zy = binToNumber(Zy, bits, fastDrop, fastScale, fastMin);
        Zxa[i] = zx;
        Zya[i] = zy;
        M = i + 1;

        if (nMax === maxIters && zx * zx + zy * zy >= escapeR2) {
          nMax = Math.min(maxIters, i + 1 + POST_BAILOUT);
        }
        if (i + 1 >= nMax) break;

        const xx = mulBin(Zx, Zx, B, half, mask);
        const yy = mulBin(Zy, Zy, B, half, mask);
        const xy = mulBin(Zx, Zy, B, half, mask);
        Zx = xx - yy + Cx0;
        Zy = xy + xy + Cy0;
      }

      return {
        Zx: Zxa.subarray(0, M),
        Zy: Zya.subarray(0, M),
        Dx: null,
        Dy: null,
        M,
        C: C(bd(Cx), bd(Cy)),
        digits,
      };
    }

    /** BigDecimal orbit (derivatives or fallback). */
    function computeReferenceBD(Cx, Cy, maxIters, digits, escapeR2, wantDeriv) {
      const r = rounding(digits);
      const Cref = C(bd(Cx), bd(Cy));
      const Cx0 = Cref.x;
      const Cy0 = Cref.y;
      let Zx = Cx0;
      let Zy = Cy0;
      let dx = wantDeriv ? BD1 : null;
      let dy = wantDeriv ? BD0 : null;

      const Zxa = new Float64Array(maxIters);
      const Zya = new Float64Array(maxIters);
      const Dxa = wantDeriv ? new Float64Array(maxIters) : null;
      const Dya = wantDeriv ? new Float64Array(maxIters) : null;

      let M = maxIters;
      let nMax = maxIters;
      const POST_BAILOUT = 10;

      for (let i = 0; i < nMax; i++) {
        const zx = toNumber(Zx);
        const zy = toNumber(Zy);
        Zxa[i] = zx;
        Zya[i] = zy;
        if (wantDeriv) {
          Dxa[i] = toNumber(dx);
          Dya[i] = toNumber(dy);
        }
        M = i + 1;

        if (nMax === maxIters && zx * zx + zy * zy >= escapeR2) {
          nMax = Math.min(maxIters, i + 1 + POST_BAILOUT);
        }
        if (i + 1 >= nMax) break;

        if (wantDeriv) {
          const ndx = add(mul(BD2, sub(mul(Zx, dx, r), mul(Zy, dy, r), r), r), BD1, r);
          const ndy = mul(BD2, add(mul(Zx, dy, r), mul(Zy, dx, r), r), r);
          dx = ndx;
          dy = ndy;
        }

        const xx = Zx.multiply(Zx, r);
        const yy = Zy.multiply(Zy, r);
        const xy = Zx.multiply(Zy, r);
        const twoxy = xy.add(xy, r);
        Zx = xx.subtract(yy, r).add(Cx0, r);
        Zy = twoxy.add(Cy0, r);
      }

      return {
        Zx: Zxa.subarray(0, M),
        Zy: Zya.subarray(0, M),
        Dx: wantDeriv ? Dxa.subarray(0, M) : null,
        Dy: wantDeriv ? Dya.subarray(0, M) : null,
        M,
        C: Cref,
        digits,
      };
    }

    /**
     * Pack orbit for GPU upload as double-single (1×vec4 per sample):
     *   orbit[i] = (x_hi, y_hi, x_lo, y_lo)  with Z ≈ hi + lo
     * orbit[0] = Z_1 = C.
     * Keeps ~48 bits through 2 Z w on the GPU (plain f32 hi+lo collapses).
     */
    function packOrbitArray(ref) {
      const { Zx, Zy, M } = ref;
      const out = new Float32Array(M * 4);
      for (let i = 0; i < M; i++) {
        const o = i * 4;
        const xh = Math.fround(Zx[i]);
        const yh = Math.fround(Zy[i]);
        out[o] = xh;
        out[o + 1] = yh;
        out[o + 2] = Math.fround(Zx[i] - xh);
        out[o + 3] = Math.fround(Zy[i] - yh);
      }
      return out;
    }

    /** @deprecated alias — prefer packOrbitArray */
    const packOrbitTexture = packOrbitArray;

    /**
     * Reference-orbit / max-iter budget from view scale:
     *   mag ≈ 1/hx, L = log10(mag)
     *   iters ≈ minIters + (55000 - minIters) · L / 15
     * so scale ~1e-15 (L=15) → ~55k.
     *
     * Examples (min=2048): 1e0→2k, 1e5→20k, 1e10→37k, 1e15→55k.
     */
    function itersForScale(hx, opts = {}) {
      const minIters = opts.minIters ?? 2048;
      const maxIters = opts.maxIters ?? 10000000;
      const s = Math.abs(typeof hx === 'number' ? hx : toNumber(bd(hx)));
      if (!(s > 0) || !Number.isFinite(s)) return minIters;
      const mag = 1 / Math.max(s, 1e-300);
      const L = Math.log10(Math.max(mag, 1));
      const n = Math.ceil(minIters + (55000 - minIters) * (L / 15));
      return Math.max(minIters, Math.min(maxIters, n));
    }

    /**
     * Bivariate Linear Approximation (BLA) for Mandelbrot.
     *
     *   z_{n+l} ≈ A z_n + B c   when |z|^2 < r2
     *
     * Mandelbrot single step (degree 2: sqr then add):
     *   A = 2 Z,  B = 1,  R = ε |A|   (= 2 ε |Z|)
     * Merge (y ∘ x):
     *   A_z = A_y A_x,  B_z = A_y B_x + B_y
     *   R_z = max(0, min(R_x, (R_y - |B_x| |c|) / |A_x|))
     *   |A_z| = |A_y| |A_x|  (complex multiply — saves a sqrt per merge)
     *
     * Orbit layout is Z_1..Z_M at indices 0..M-1 (no Z_0), so alignment is
     * m ≡ 0 (mod 2^level).
     *
     * Levels below minLevel (default 0) are merged through then dropped from the
     * GPU pack. Default ε = 2^-24 (Fraktaler-3 / f32 mantissa).
     */

    /** @typedef {{ Ax: number, Ay: number, Bx: number, By: number, r2: number, l: number }} BlaEntry */

    /** Reused ping-pong slab across builds (grows with max M seen). */
    let _slab = null;
    let _slabM = 0;

    function buildBLA(ref, opts = {}) {
      const eps = opts.eps ?? Math.pow(2, -24);
      const cAbs = opts.cAbs ?? 0;
      const M = ref.M;
      if (M < 1) {
        return {
          M: 0, L: 0, minLevel: 0, levels: null, offsets: new Uint32Array(0),
          entries: new Float32Array(0), entryCount: 0, entriesU32: new Uint32Array(0),
        };
      }

      const L = ilog2(Math.max(M - 1, 1)) + 1;
      const minLevel = Math.max(0, Math.min(opts.minLevel ?? 0, L));

      const levelWidths = new Uint32Array(L + 1);
      levelWidths[0] = M;
      for (let level = 1; level <= L; level++) {
        levelWidths[level] = (levelWidths[level - 1] + 1) >> 1;
      }
      const offsets = new Uint32Array(L + 1);
      let entryCount = 0;
      for (let level = minLevel; level <= L; level++) {
        offsets[level] = entryCount;
        entryCount += levelWidths[level];
      }
      const entries = new Float32Array(entryCount * 8);
      const entriesU32 = new Uint32Array(entries.buffer);

      // 14×f64 channels: p/c × (Ax,Ay,Bx,By,R,Aabs,Babs) + 2×u32 L-skip
      const channels = 14;
      const need = M * channels * 8 + M * 2 * 4;
      if (!_slab || _slabM < M || _slab.byteLength < need) {
        _slabM = M;
        _slab = new ArrayBuffer(need);
      }
      const cap = _slabM;
      const f64 = new Float64Array(_slab, 0, cap * channels);
      const u32 = new Uint32Array(_slab, cap * channels * 8, cap * 2);
      u32.fill(0, 0, M);
      u32.fill(0, cap, cap + M);

      let pAx = f64.subarray(0, M);
      let pAy = f64.subarray(cap, cap + M);
      let pBx = f64.subarray(cap * 2, cap * 2 + M);
      let pBy = f64.subarray(cap * 3, cap * 3 + M);
      let pR = f64.subarray(cap * 4, cap * 4 + M);
      let pAabs = f64.subarray(cap * 5, cap * 5 + M);
      let pBabs = f64.subarray(cap * 6, cap * 6 + M);
      let cAx = f64.subarray(cap * 7, cap * 7 + M);
      let cAy = f64.subarray(cap * 8, cap * 8 + M);
      let cBx = f64.subarray(cap * 9, cap * 9 + M);
      let cBy = f64.subarray(cap * 10, cap * 10 + M);
      let cR = f64.subarray(cap * 11, cap * 11 + M);
      let cAabs = f64.subarray(cap * 12, cap * 12 + M);
      let cBabs = f64.subarray(cap * 13, cap * 13 + M);
      let pL = u32.subarray(0, M);
      let cL = u32.subarray(cap, cap + M);

      const Zx = ref.Zx;
      const Zy = ref.Zy;
      const pack0 = minLevel === 0;
      const base0 = pack0 ? offsets[0] : 0;
      const useCAbs = cAbs > 0;

      for (let i = 0; i < M; i++) {
        const ax = 2 * Zx[i];
        const ay = 2 * Zy[i];
        const a2 = ax * ax + ay * ay;
        if (!(a2 > 1e-60)) continue;
        const Aabs = Math.sqrt(a2);
        const R = Math.max(0, eps * Aabs - cAbs / Aabs);
        pAx[i] = ax;
        pAy[i] = ay;
        pBx[i] = 1;
        pBy[i] = 0;
        pR[i] = R;
        pAabs[i] = Aabs;
        pBabs[i] = 1;
        pL[i] = 1;
        if (pack0) {
          const o = (base0 + i) * 8;
          entries[o] = ax;
          entries[o + 1] = ay;
          entries[o + 2] = 1;
          entries[o + 3] = 0;
          entries[o + 4] = R * R;
          entriesU32[o + 5] = 1;
        }
      }

      let w = M;

      for (let level = 1; level <= L; level++) {
        const dstW = levelWidths[level];
        cL.fill(0, 0, dstW);

        const shift = level - 1;
        const doPack = level >= minLevel;
        const baseIdx = doPack ? offsets[level] : 0;

        for (let dst = 0; dst < dstW; dst++) {
          const mx = dst << 1;
          const lx = pL[mx];
          if (!lx) continue;

          const my = mx + 1;
          if (my < w && pL[my] !== 0 && (my << shift) + 1 < M) {
            const xAx = pAx[mx], xAy = pAy[mx], xBx = pBx[mx], xBy = pBy[mx], Rx = pR[mx];
            const yAx = pAx[my], yAy = pAy[my], yBx = pBx[my], yBy = pBy[my], Ry = pR[my];
            const xA = pAabs[mx];

            const Ax = yAx * xAx - yAy * xAy;
            const Ay = yAx * xAy + yAy * xAx;
            const Bx = yAx * xBx - yAy * xBy + yBx;
            const By = yAx * xBy + yAy * xBx + yBy;
            if (!(Ax === Ax && Ay === Ay && Bx === Bx && By === By)) continue;
            if (Ax === Infinity || Ax === -Infinity || Ay === Infinity || Ay === -Infinity
              || Bx === Infinity || Bx === -Infinity || By === Infinity || By === -Infinity) {
              continue;
            }

            let Rz = Rx;
            if (xA > 0) {
              const cand = useCAbs ? (Ry - pBabs[mx] * cAbs) / xA : Ry / xA;
              if (cand < Rz) Rz = cand;
              if (Rz < 0) Rz = 0;
            }

            const ly = pL[my];
            const lsum = lx + ly;
            cAx[dst] = Ax;
            cAy[dst] = Ay;
            cBx[dst] = Bx;
            cBy[dst] = By;
            cR[dst] = Rz;
            cAabs[dst] = xA * pAabs[my];
            cBabs[dst] = Math.sqrt(Bx * Bx + By * By);
            cL[dst] = lsum;

            if (doPack) {
              const o = (baseIdx + dst) * 8;
              entries[o] = Ax;
              entries[o + 1] = Ay;
              entries[o + 2] = Bx;
              entries[o + 3] = By;
              entries[o + 4] = Rz * Rz;
              entriesU32[o + 5] = lsum;
            }
          } else {
            const ax = pAx[mx], ay = pAy[mx], bx = pBx[mx], by = pBy[mx], r = pR[mx];
            cAx[dst] = ax;
            cAy[dst] = ay;
            cBx[dst] = bx;
            cBy[dst] = by;
            cR[dst] = r;
            cAabs[dst] = pAabs[mx];
            cBabs[dst] = pBabs[mx];
            cL[dst] = lx;
            if (doPack) {
              const o = (baseIdx + dst) * 8;
              entries[o] = ax;
              entries[o + 1] = ay;
              entries[o + 2] = bx;
              entries[o + 3] = by;
              entries[o + 4] = r * r;
              entriesU32[o + 5] = lx;
            }
          }
        }

        let t;
        t = pAx; pAx = cAx; cAx = t;
        t = pAy; pAy = cAy; cAy = t;
        t = pBx; pBx = cBx; cBx = t;
        t = pBy; pBy = cBy; cBy = t;
        t = pR; pR = cR; cR = t;
        t = pAabs; pAabs = cAabs; cAabs = t;
        t = pBabs; pBabs = cBabs; cBabs = t;
        t = pL; pL = cL; cL = t;
        w = dstW;
      }

      return {
        M, L, minLevel, levels: null, offsets, entries, entryCount, entriesU32,
      };
    }

    /** Pack offsets+entries into one buffer for a single storage binding.
     *  Layout: u32 L, u32 M, u32 minLevel, u32 entryCount,
     *          u32 offsets[64] (fixed, unused slots 0),
     *          f32 entries[entryCount * 8]
     */
    function packBLABuffer(bla) {
      if (!bla || !bla.M) {
        const empty = new ArrayBuffer(16 + 64 * 4 + 32);
        return new Float32Array(empty);
      }
      const { L, M, offsets, entries } = bla;
      const minLevel = bla.minLevel ?? 0;
      const headerU32 = 4 + 64; // L,M,minLevel,entryCount + 64 offsets
      const bytes = headerU32 * 4 + entries.byteLength;
      const buf = new ArrayBuffer(((bytes + 15) & ~15));
      const u32 = new Uint32Array(buf);
      const f32 = new Float32Array(buf);
      u32[0] = L;
      u32[1] = M;
      u32[2] = minLevel;
      u32[3] = entries.length / 8;
      for (let i = 0; i <= L; i++) {
        u32[4 + i] = offsets[i];
      }
      f32.set(entries, headerU32);
      return f32;
    }

    function ilog2(n) {
      let r = 0;
      n = n >>> 0;
      while (n >>= 1) r++;
      return r;
    }

    /**
     * Minibrot nucleus lock: ball-arithmetic period find + Newton on Z_p(c) = 0.
     *
     * A period-p nucleus satisfies f_c^p(0) = 0. Once locked, the reference orbit
     * never escapes and can be repeated modulo p for deep continuous zoom.
     */

    const ESCAPE2 = 16; // |Z| > 4

    function cdiv(ax, ay, bx, by, r) {
      const den = add(mul(bx, bx, r), mul(by, by, r), r);
      if (cmp(den, BD0) === 0) return null;
      return {
        x: div(add(mul(ax, bx, r), mul(ay, by, r), r), den, r),
        y: div(sub(mul(ay, bx, r), mul(ax, by, r), r), den, r),
      };
    }

    function hypotApprox(x, y) {
      return Math.hypot(toNumber(x), toNumber(y));
    }

    /**
     * Iterate a ball (center orbit + radius) at sample c.
     * Returns the first period p where 0 lies inside the Z ball, or 0.
     */
    function ballPeriod(cx, cy, radius, maxP, digits) {
      const rctx = rounding(digits);
      let zx = BD0;
      let zy = BD0;
      let rad = 0;
      const r0 = Math.max(0, radius);
      const maxN = Math.max(2, maxP | 0);

      for (let n = 1; n <= maxN; n++) {
        const xx = mul(zx, zx, rctx);
        const yy = mul(zy, zy, rctx);
        const xy = mul(zx, zy, rctx);
        const nzx = add(sub(xx, yy, rctx), cx, rctx);
        const nzy = add(add(xy, xy, rctx), cy, rctx);
        const zAbs = hypotApprox(zx, zy);
        // |z²| radius ≈ 2|z|r + r², plus the input ball of c.
        rad = 2 * zAbs * rad + rad * rad + r0;
        zx = nzx;
        zy = nzy;
        const zn = hypotApprox(zx, zy);
        if (!Number.isFinite(zn) || zn * zn > ESCAPE2) return 0;
        if (n >= 1 && zn < rad) return n;
      }
      return 0;
    }

    /** Evaluate Z_p and dZ_p/dc at c (Z_0 = 0, D_0 = 0). */
    function evalZp(cx, cy, p, digits) {
      const r = rounding(digits);
      let zx = BD0;
      let zy = BD0;
      let dx = BD0;
      let dy = BD0;
      const n = Math.max(1, p | 0);
      for (let i = 0; i < n; i++) {
        const ndx = add(mul(BD2, sub(mul(zx, dx, r), mul(zy, dy, r), r), r), BD1, r);
        const ndy = mul(BD2, add(mul(zx, dy, r), mul(zy, dx, r), r), r);
        const xx = mul(zx, zx, r);
        const yy = mul(zy, zy, r);
        const xy = mul(zx, zy, r);
        zx = add(sub(xx, yy, r), cx, r);
        zy = add(add(xy, xy, r), cy, r);
        dx = ndx;
        dy = ndy;
      }
      return { zx, zy, dx, dy };
    }

    /**
     * 4–6 Newton steps on Z_p(c) = 0.
     * @returns {{ x, y, period: number } | null}
     */
    function newtonNucleus(cx, cy, period, digits, steps = 6) {
      const r = rounding(digits);
      let x = bd(cx);
      let y = bd(cy);
      const p = period | 0;
      if (p < 1) return null;
      const eps = Math.pow(10, -Math.max(4, (digits | 0) - 4));

      for (let k = 0; k < steps; k++) {
        const ev = evalZp(x, y, p, digits);
        const mag = hypotApprox(ev.zx, ev.zy);
        if (mag < eps) return { x, y, period: p };
        const delta = cdiv(ev.zx, ev.zy, ev.dx, ev.dy, r);
        if (!delta) return null;
        x = sub(x, delta.x, r);
        y = sub(y, delta.y, r);
      }
      const ev = evalZp(x, y, p, digits);
      if (hypotApprox(ev.zx, ev.zy) < eps * 100) return { x, y, period: p };
      return hypotApprox(ev.zx, ev.zy) < 1e-8 ? { x, y, period: p } : null;
    }

    /**
     * Reference-point search and auto iteration budget for deep-zoom Mandelbrot.
     *
     * searchOriginFromPrevImage: 10×10 probes into prior G-buffer (interior then max-lognu).
     * searchOrigin: legacy CPU Mandelbrot probe grid (optional).
     * autoIterations: Distance Estimation Hybrid (scale floor + DE probes + local double).
     */

    /** Neighbors (4-connected) for local DE filament checks. */
    const DE_NEIGHBORS = [[1, 0], [-1, 0], [0, 1], [0, -1]];

    /**
     * Sample a probe grid with exterior distance estimates.
     * @param {{ x, y, hx, hy, phi?: number }} aim
     * @param {number} maxIters
     * @returns {{
     *   size: number,
     *   escaped: Uint8Array,
     *   iters: Int32Array,
     *   dist: Float64Array,
     *   nMin: number,
     *   nMax: number,
     *   nMaxExceptCenter: number,
     *   pixelSpacing: number,
     *   useFloat: boolean,
     * }}
     */
    function probeDEGrid(aim, maxIters, opts = {}) {
      const n = opts.grid != null ? opts.grid : 8;
      const phi = aim.phi || 0;
      const cos = Math.cos(phi);
      const sin = Math.sin(phi);
      const win = {
        x: bd(aim.x),
        y: bd(aim.y),
        hx: bd(aim.hx),
        hy: bd(aim.hy),
      };
      const dig = digitsForScale(win.hx);
      const r = rounding(dig);
      const hxN = Math.abs(toNumber(win.hx));
      const useFloat = Number.isFinite(hxN) && hxN > 1e-12;
      const cx0 = toNumber(win.x);
      const cy0 = toNumber(win.y);
      const hx = toNumber(win.hx);
      const hy = toNumber(win.hy);
      const size = n + 1;
      const mid = (size / 2) | 0;
      const count = size * size;
      const escaped = new Uint8Array(count);
      const iters = new Int32Array(count);
      const dist = new Float64Array(count);
      // Probe spacing ≈ half-width / (grid/2) = 2 hx / n
      const pixelSpacing = (Number.isFinite(hx) && n > 0) ? (2 * Math.abs(hx) / n) : 0;

      let nMin = -1;
      let nMax = -1;
      let nMaxExceptCenter = -1;

      for (let j = 0; j < size; j++) {
        const fy = 1 - 2 * j / n;
        for (let i = 0; i < size; i++) {
          const fx = 2 * i / n - 1;
          const sample = samplePoint(win, fx, fy, cos, sin, r, useFloat, cx0, cy0, hx, hy);
          const p = useFloat
            ? probeDE_F(sample.cx, sample.cy, maxIters)
            : probeDE_BD(sample.Cx, sample.Cy, maxIters, r);
          const idx = j * size + i;
          escaped[idx] = p.escaped ? 1 : 0;
          iters[idx] = p.n;
          dist[idx] = p.dist;
          if (nMin < 0 || p.n < nMin) nMin = p.n;
          if (nMax < 0 || p.n > nMax) nMax = p.n;
          const nearCenter = Math.abs(i - mid) <= 1 && Math.abs(j - mid) <= 1;
          if (!nearCenter && (nMaxExceptCenter < 0 || p.n > nMaxExceptCenter)) {
            nMaxExceptCenter = p.n;
          }
        }
      }

      if (nMin < 0) nMin = 0;
      if (nMax < 0) nMax = 0;
      if (nMaxExceptCenter < 0) nMaxExceptCenter = nMax;
      return {
        size, escaped, iters, dist, nMin, nMax, nMaxExceptCenter, pixelSpacing, useFloat,
      };
    }

    /**
     * Indices of unescaped probes that border a very-close exterior (filament tile).
     * True deep interior next to a smooth boundary is filtered out later: we only
     * keep doubling when a higher budget makes such a candidate escape.
     */
    function filamentCandidates(grid, distThresh) {
      const { size, escaped, dist } = grid;
      /** @type {number[]} */
      const out = [];
      for (let j = 0; j < size; j++) {
        for (let i = 0; i < size; i++) {
          const idx = j * size + i;
          if (escaped[idx]) continue;
          for (const [di, dj] of DE_NEIGHBORS) {
            const ni = i + di;
            const nj = j + dj;
            if (ni < 0 || nj < 0 || ni >= size || nj >= size) continue;
            const nidx = nj * size + ni;
            if (escaped[nidx] && dist[nidx] < distThresh) {
              out.push(idx);
              break;
            }
          }
        }
      }
      return out;
    }

    /**
     * Distance Estimation Hybrid iteration budget.
     * Scale floor + DE probe grid; for tiles where an unescaped probe borders a
     * thin filament (small exterior DE), double max_iter locally and re-probe.
     * Stop when candidates stay unescaped (true interior) or the cap is hit.
     *
     * @param {{ x, y, hx, hy, phi?: number }} aim
     * @param {number} prevIters
     */
    function autoIterations(aim, prevIters = 2048, opts = {}) {
      const cap = opts.maxIters != null ? opts.maxIters : 10000000;
      const minIters = opts.minIters != null ? opts.minIters : 2048;
      const scaleFloor = itersForScale(aim.hx, { minIters, maxIters: cap });
      let n = Math.max(minIters, scaleFloor, prevIters | 0);
      const hxN = Math.abs(toNumber(bd(aim.hx)));
      // Deep zoom: skip float Mandelbrot probes (would force BigDecimal DE).
      if (!(hxN > 1e-12)) {
        return Math.max(minIters, Math.min(cap, n | 0));
      }

      const maxDoubles = opts.maxDoubles != null ? opts.maxDoubles : 8;
      // DE below this fraction of probe spacing ⇒ filament through the tile.
      const deFrac = opts.deFrac != null ? opts.deFrac : 0.5;

      let budget = Math.min(cap, n | 0);
      let grid = probeDEGrid(aim, budget, opts);
      if (!grid.useFloat || !(grid.pixelSpacing > 0)) {
        return Math.max(minIters, Math.min(cap, budget));
      }

      // All probes "interior": may be under-iterated detail. Probe-double until
      // something escapes; if nothing ever does, keep the scale-floor budget.
      if (grid.nMax >= budget && grid.escaped.every((e) => !e)) {
        const floor = budget;
        for (let pass = 0; pass < maxDoubles; pass++) {
          const next = Math.min(cap, budget * 2);
          if (next <= budget) break;
          const grid2 = probeDEGrid(aim, next, opts);
          budget = next;
          grid = grid2;
          n = next;
          if (grid2.escaped.some((e) => e)) break;
        }
        if (!grid.escaped.some((e) => e)) {
          return Math.max(minIters, Math.min(cap, floor));
        }
      }

      // Honor escaped-probe peak (with light headroom).
      const escapedMax = escapedPeak(grid);
      if (escapedMax > 0) {
        const withHeadroom = Math.min(cap, (escapedMax * 1.25) | 0);
        if (withHeadroom > budget) {
          n = Math.max(n, withHeadroom);
          budget = Math.min(cap, n | 0);
          grid = probeDEGrid(aim, budget, opts);
        }
      }

      for (let pass = 0; pass < maxDoubles; pass++) {
        const thresh = grid.pixelSpacing * deFrac;
        const cands = filamentCandidates(grid, thresh);
        if (cands.length === 0) break;

        const next = Math.min(cap, budget * 2);
        if (next <= budget) break;

        const grid2 = probeDEGrid(aim, next, opts);
        let progressed = false;
        for (const idx of cands) {
          if (grid2.escaped[idx]) {
            progressed = true;
            break;
          }
        }
        // Higher budget did not liberate any filament candidate → true interior.
        if (!progressed) break;

        budget = next;
        grid = grid2;
        n = next;
      }

      return Math.max(minIters, Math.min(cap, n | 0));
    }

    /** Max iteration among escaped probes (0 if none escaped). */
    function escapedPeak(grid) {
      let peak = 0;
      for (let i = 0; i < grid.iters.length; i++) {
        if (grid.escaped[i] && grid.iters[i] > peak) peak = grid.iters[i];
      }
      return peak;
    }

    /** Same clip↔complex map as the compute shader / overlay. */
    function viewToComplex(win, fx, fy, cos, sin, r) {
      const zx = mul(win.hx, bd(fx), r);
      const zy = mul(win.hy, bd(fy), r);
      return {
        x: add(win.x, sub(mul(zx, bd(cos), r), mul(zy, bd(sin), r), r), r),
        y: add(win.y, add(mul(zx, bd(sin), r), mul(zy, bd(cos), r), r), r),
      };
    }

    function samplePoint(win, fx, fy, cos, sin, r, useFloat, cx0, cy0, hx, hy) {
      if (useFloat) {
        const zx = hx * fx;
        const zy = hy * fy;
        return {
          cx: cx0 + zx * cos - zy * sin,
          cy: cy0 + zx * sin + zy * cos,
          Cx: null,
          Cy: null,
        };
      }
      const p = viewToComplex(win, fx, fy, cos, sin, r);
      return { cx: 0, cy: 0, Cx: p.x, Cy: p.y };
    }

    /**
     * Float Mandelbrot probe with running derivative for exterior DE:
     *   z ← z²+c,  dz ← 2 z dz + 1  (dz₀ = 0)
     *   d ≈ |z| ln|z| / |dz|  when escaped
     */
    function probeDE_F(cx, cy, maxIters) {
      let zx = 0;
      let zy = 0;
      let dx = 0;
      let dy = 0;
      for (let i = 0; i < maxIters; i++) {
        const xx = zx * zx;
        const yy = zy * zy;
        const r2 = xx + yy;
        if (r2 > 256) {
          const absZ = Math.sqrt(r2);
          const absDz = Math.hypot(dx, dy);
          const dist = absDz > 0 ? (absZ * Math.log(absZ)) / absDz : Infinity;
          return { n: i, escaped: true, dist };
        }
        // dz ← 2 z dz + 1
        const ndx = 2 * (zx * dx - zy * dy) + 1;
        const ndy = 2 * (zx * dy + zy * dx);
        zy = 2 * zx * zy + cy;
        zx = xx - yy + cx;
        dx = ndx;
        dy = ndy;
      }
      return { n: maxIters, escaped: false, dist: 0 };
    }

    /** BigDecimal probe with DE (used only if float probes are unavailable). */
    function probeDE_BD(Cx, Cy, maxIters, r) {
      let zx = BD0;
      let zy = BD0;
      let dx = BD0;
      let dy = BD0;
      const er2 = bd(256);
      const two = bd(2);
      const one = bd(1);
      for (let i = 0; i < maxIters; i++) {
        const xx = mul(zx, zx, r);
        const yy = mul(zy, zy, r);
        const r2 = add(xx, yy, r);
        if (cmp(r2, er2) >= 0) {
          const absZ = Math.sqrt(Math.max(toNumber(r2), 0));
          const absDz = Math.hypot(toNumber(dx), toNumber(dy));
          const dist = absDz > 0 && absZ > 0 ? (absZ * Math.log(absZ)) / absDz : Infinity;
          return { n: i, escaped: true, dist };
        }
        // dz ← 2 z dz + 1
        const ndx = add(mul(two, sub(mul(zx, dx, r), mul(zy, dy, r), r), r), one, r);
        const ndy = mul(two, add(mul(zx, dy, r), mul(zy, dx, r), r), r);
        const xy2 = mul(mul(zx, zy, r), two, r);
        zx = add(sub(xx, yy, r), Cx, r);
        zy = add(xy2, Cy, r);
        dx = ndx;
        dy = ndy;
      }
      return { n: maxIters, escaped: false, dist: 0 };
    }

    /**
     * Reference job for the background worker: Newton nucleus from a seed point,
     * then orbit pack and optional BLA.
     */

    const BLA_EPS = Math.pow(2, -24);
    const AUTO_BLA_ITERS = 60000;
    const MAX_ITERS = 10000000;

    function repeatPeriodicOrbit(ref, period, maxIters) {
      const p = Math.max(1, period | 0);
      const M = Math.max(1, maxIters | 0);
      const srcM = Math.max(1, ref.M | 0);
      const cycle = Math.max(1, Math.min(p, srcM));
      const Zx = new Float64Array(M);
      const Zy = new Float64Array(M);
      for (let i = 0; i < M; i++) {
        const s = i % cycle;
        Zx[i] = ref.Zx[s];
        Zy[i] = ref.Zy[s];
      }
      return {
        Zx,
        Zy,
        Dx: null,
        Dy: null,
        M,
        C: ref.C,
        digits: ref.digits,
      };
    }

    function viewCAbs(aim, origin, digits) {
      const r = rounding(digits);
      const hx = Math.abs(toNumber(bd(aim.hx)));
      const hy = Math.abs(toNumber(bd(aim.hy != null ? aim.hy : aim.hx)));
      const dx = toNumber(sub(bd(aim.x), bd(origin.x), r));
      const dy = toNumber(sub(bd(aim.y), bd(origin.y), r));
      return Math.hypot(dx, dy) + Math.hypot(hx, hy);
    }

    /**
     * Newton-Raphson reference from the mouse guess.
     * Falls back to the guess itself when no nucleus locks inside the view neighborhood.
     */
    function referenceFromGuess(seedX, seedY, aim, digits, maxIters) {
      const hx = Math.abs(toNumber(bd(aim.hx)));
      const hy = Math.abs(toNumber(bd(aim.hy != null ? aim.hy : aim.hx)));
      const radius = Math.max(hx, hy, 1e-300) * 0.75;
      const maxPeriod = Math.max(2, Math.min(maxIters | 0, 4096));
      try {
        const period = ballPeriod(bd(seedX), bd(seedY), radius, maxPeriod, digits);
        if (period > 0) {
          let locked = newtonNucleus(seedX, seedY, period, digits, 6);
          if (!locked) locked = newtonNucleus(seedX, seedY, period, digits, 12);
          if (!locked) locked = newtonNucleus(seedX, seedY, period, digits, 24);
          if (locked) {
            const r = rounding(digits);
            const dx = Math.abs(toNumber(sub(locked.x, bd(aim.x), r)));
            const dy = Math.abs(toNumber(sub(locked.y, bd(aim.y), r)));
            const limit = Math.max(hx, hy, 1e-300) * 8;
            if (dx <= limit && dy <= limit) {
              return {
                x: locked.x,
                y: locked.y,
                period: locked.period,
                method: 'nucleus',
              };
            }
          }
        }
      } catch {
        // Keep the mouse guess if Newton cannot lock a nucleus.
      }
      return { x: bd(seedX), y: bd(seedY), period: 0, method: 'guess' };
    }

    /**
     * @param {object} job
     * @param {{ shouldAbort?: () => boolean }} [hooks]
     * @returns {object | null}
     */
    function runReferenceJob(job, hooks = {}) {
      const shouldAbort = typeof hooks.shouldAbort === 'function' ? hooks.shouldAbort : () => false;
      const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();

      const aim = {
        x: job.aimX,
        y: job.aimY,
        hx: job.hx,
        hy: job.hy != null ? job.hy : job.hx,
        phi: job.phi || 0,
      };
      const digits = job.digits != null ? job.digits | 0 : 20;
      const prevIters = job.prevIters != null ? job.prevIters | 0 : 2048;

      let imax = prevIters;
      if (job.autoIters !== false) {
        imax = autoIterations(aim, prevIters, {
          maxIters: MAX_ITERS,
          minIters: 2048,
          grid: 8,
        });
      }
      if (job.itersOverride != null) {
        imax = Math.max(imax, job.itersOverride | 0);
      }
      imax = Math.min(MAX_ITERS, Math.max(1, imax | 0));

      let useBla = job.useBla === true;
      if (job.autoBla !== false && prevIters <= AUTO_BLA_ITERS && imax > AUTO_BLA_ITERS) {
        useBla = true;
      }

      if (shouldAbort()) return null;

      const seedX = job.seedX != null ? job.seedX : aim.x;
      const seedY = job.seedY != null ? job.seedY : aim.y;
      const picked = job.centerOrigin
        ? { x: bd(aim.x), y: bd(aim.y), period: 0, method: 'center' }
        : referenceFromGuess(seedX, seedY, aim, digits, imax);

      if (shouldAbort()) return null;

      let ref;
      if (picked.period > 0) {
        const one = computeReference(picked.x, picked.y, Math.max(picked.period, 2), {
          digits,
          escapeR2: 65536,
        });
        ref = repeatPeriodicOrbit(one, picked.period, imax);
      } else {
        ref = computeReference(picked.x, picked.y, imax, {
          digits,
          scale: aim.hx,
        });
      }
      if (!ref || shouldAbort()) return null;

      const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
      const wantBla = useBla && imax >= 4096;
      const cAbs = viewCAbs(aim, picked, digits);
      const bla = wantBla
        ? buildBLA(ref, { eps: BLA_EPS, cAbs, minLevel: 0 })
        : null;
      const blaBuffer = bla ? packBLABuffer(bla) : null;
      const orbit = packOrbitTexture(ref);
      const t2 = typeof performance !== 'undefined' ? performance.now() : Date.now();

      return {
        gen: job.gen,
        originX: bd(picked.x).toString(),
        originY: bd(picked.y).toString(),
        method: picked.method,
        period: picked.period | 0,
        imax,
        useBla: wantBla,
        digits,
        orbit,
        blaBuffer,
        refMs: (t1 - t0) | 0,
        blaMs: (t2 - t1) | 0,
      };
    }

    /**
     * Single background worker for Newton reference selection, orbit, and BLA.
     * A newer generation cancels the in-flight job.
     */

    let currentGen = 0;

    self.onmessage = (ev) => {
      const msg = ev.data || {};
      if (msg.type === 'cancel') {
        currentGen = Math.max(currentGen, msg.gen | 0);
        return;
      }
      if (msg.type !== 'prepare') return;

      const gen = msg.gen | 0;
      currentGen = gen;

      try {
        const result = runReferenceJob(msg, {
          shouldAbort: () => currentGen !== gen,
        });
        if (!result || currentGen !== gen) {
          self.postMessage({ type: 'aborted', gen });
          return;
        }
        const transfer = [];
        if (result.orbit && result.orbit.buffer) transfer.push(result.orbit.buffer);
        if (result.blaBuffer && result.blaBuffer.buffer) transfer.push(result.blaBuffer.buffer);
        self.postMessage({ type: 'ready', ...result }, transfer);
      } catch (err) {
        self.postMessage({
          type: 'error',
          gen,
          message: String(err && err.message ? err.message : err),
        });
      }
    };

}());
//# sourceMappingURL=ref-worker.js.map
