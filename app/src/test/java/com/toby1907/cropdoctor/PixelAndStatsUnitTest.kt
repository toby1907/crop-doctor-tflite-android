package com.toby1907.cropdoctor

import com.toby1907.cropdoctor.ml.PixelBufferUtils
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

class PixelAndStatsUnitTest {

    @Test
    fun packArgbPixels_preservesRaw0To255RgbRangeWithoutDividingBy255() {
        val pixels = IntArray(PixelBufferUtils.INPUT_WIDTH * PixelBufferUtils.INPUT_HEIGHT)
        // Pixel 0: ARGB(255, 200, 128, 15)
        pixels[0] = (0xFF shl 24) or (200 shl 16) or (128 shl 8) or 15
        // Pixel 1: ARGB(255, 0, 255, 42)
        pixels[1] = (0xFF shl 24) or (0 shl 16) or (255 shl 8) or 42

        val buffer = ByteBuffer
            .allocateDirect(PixelBufferUtils.INPUT_BYTE_SIZE)
            .order(ByteOrder.nativeOrder())

        PixelBufferUtils.packArgbPixelsToRawRgbFloatBuffer(pixels, buffer)

        assertEquals(200f, buffer.getFloat(), 1e-6f)
        assertEquals(128f, buffer.getFloat(), 1e-6f)
        assertEquals(15f, buffer.getFloat(), 1e-6f)
        assertEquals(0f, buffer.getFloat(), 1e-6f)
        assertEquals(255f, buffer.getFloat(), 1e-6f)
        assertEquals(42f, buffer.getFloat(), 1e-6f)
    }

    @Test
    fun computeDescriptiveStats_matchesExactMeanSdMedianAndCi() {
        val values = doubleArrayOf(10.0, 12.0, 14.0, 16.0, 18.0)
        val stats = PixelBufferUtils.computeDescriptiveStats(values)

        assertEquals(5, stats.count)
        assertEquals(14.0, stats.mean, 1e-6)
        assertEquals(3.16227766, stats.sd, 1e-5)
        assertEquals(14.0, stats.median, 1e-6)
        assertTrue(stats.ci95Low < stats.mean && stats.ci95High > stats.mean)
        assertEquals((stats.sd / 14.0) * 100.0, stats.cvPercent, 1e-5)
    }

    @Test
    fun normalizeBatteryCurrentToMa_handlesSignedMicroAmpsAndMilliAmps() {
        // Typical Samsung Android 14 negative discharge reading in uA (-345,000 uA = 345.0 mA)
        assertEquals(345.0, PixelBufferUtils.normalizeBatteryCurrentToMa(-345_000), 1e-6)
        // Positive uA reading
        assertEquals(210.5, PixelBufferUtils.normalizeBatteryCurrentToMa(210_500), 1e-6)
        // Firmware already reporting mA
        assertEquals(280.0, PixelBufferUtils.normalizeBatteryCurrentToMa(-280), 1e-6)
    }
}
