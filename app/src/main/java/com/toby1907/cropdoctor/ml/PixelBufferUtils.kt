package com.toby1907.cropdoctor.ml

import java.nio.ByteBuffer
import kotlin.math.abs
import kotlin.math.sqrt

data class DescriptiveStats(
    val count: Int,
    val mean: Double,
    val sd: Double,
    val median: Double,
    val p95: Double,
    val ci95Low: Double,
    val ci95High: Double,
    val cvPercent: Double
)

object PixelBufferUtils {
    const val INPUT_WIDTH = 224
    const val INPUT_HEIGHT = 224
    const val CHANNELS = 3
    const val FLOAT_BYTES = 4
    const val INPUT_BYTE_SIZE = FLOAT_BYTES * INPUT_WIDTH * INPUT_HEIGHT * CHANNELS

    /**
     * Packs ARGB_8888 pixels into a direct float32 ByteBuffer in raw [0, 255] RGB order.
     * Deliberately does NOT divide by 255 because both Keras MobileNetV3Small and
     * EfficientNetB0 embed internal rescaling layers expecting raw [0, 255] inputs.
     */
    fun packArgbPixelsToRawRgbFloatBuffer(argbPixels: IntArray, targetBuffer: ByteBuffer) {
        require(argbPixels.size == INPUT_WIDTH * INPUT_HEIGHT) {
            "Expected ${INPUT_WIDTH * INPUT_HEIGHT} pixels, got ${argbPixels.size}"
        }
        require(targetBuffer.capacity() >= INPUT_BYTE_SIZE) {
            "Target ByteBuffer capacity ${targetBuffer.capacity()} < $INPUT_BYTE_SIZE"
        }

        targetBuffer.rewind()
        for (pixel in argbPixels) {
            val r = ((pixel shr 16) and 0xFF).toFloat()
            val g = ((pixel shr 8) and 0xFF).toFloat()
            val b = (pixel and 0xFF).toFloat()
            targetBuffer.putFloat(r)
            targetBuffer.putFloat(g)
            targetBuffer.putFloat(b)
        }
        targetBuffer.rewind()
    }

    /**
     * Computes sample descriptive statistics (mean, sample SD, median, p95, 95% CI, CV%).
     */
    fun computeDescriptiveStats(values: DoubleArray): DescriptiveStats {
        require(values.isNotEmpty()) { "Cannot compute statistics on empty array" }
        val n = values.size
        val mean = values.average()
        val variance = if (n > 1) {
            values.sumOf { (it - mean) * (it - mean) } / (n - 1)
        } else {
            0.0
        }
        val sd = sqrt(variance)
        val sorted = values.sorted()
        val median = if (n % 2 == 1) {
            sorted[n / 2]
        } else {
            (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
        }
        val p95Index = ((0.95 * (n - 1)).toInt()).coerceIn(0, n - 1)
        val p95 = sorted[p95Index]

        // Student-t critical value for 95% CI: 1.9842 for df=99 (N=100), 1.96 for large N
        val tCrit = if (n == 100) 1.9842 else 1.96
        val sem = if (n > 1) sd / sqrt(n.toDouble()) else 0.0
        val margin = tCrit * sem
        val cv = if (mean != 0.0) (sd / abs(mean)) * 100.0 else 0.0

        return DescriptiveStats(
            count = n,
            mean = mean,
            sd = sd,
            median = median,
            p95 = p95,
            ci95Low = mean - margin,
            ci95High = mean + margin,
            cvPercent = cv
        )
    }

    /**
     * Converts Android BatteryManager.BATTERY_PROPERTY_CURRENT_NOW to positive milliamperes (mA).
     * Most modern Qualcomm/Samsung Android 12-14 devices report microamperes (uA);
     * values with |raw| > 10,000 are scaled from uA to mA, while smaller values are kept as mA.
     */
    fun normalizeBatteryCurrentToMa(rawCurrentNow: Int): Double {
        val absRaw = abs(rawCurrentNow.toDouble())
        return if (absRaw > 10_000.0) absRaw / 1000.0 else absRaw
    }

    fun formatClassName(rawLabel: String): String {
        return rawLabel
            .replace("___", " — ")
            .replace("_", " ")
            .replace("  ", " ")
            .trim()
    }
}
