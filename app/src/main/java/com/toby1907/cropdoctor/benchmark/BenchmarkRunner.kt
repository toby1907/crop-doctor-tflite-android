package com.toby1907.cropdoctor.benchmark

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.SystemClock
import com.toby1907.cropdoctor.ml.DescriptiveStats
import com.toby1907.cropdoctor.ml.DiseaseClassifier
import com.toby1907.cropdoctor.ml.PixelBufferUtils
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.abs

data class GoldenParityResult(
    val modelFileName: String,
    val totalImages: Int,
    val top1Matches: Int,
    val maxAbsProbDiff: Float,
    val passed: Boolean,
    val details: String
)

data class BenchmarkSummary(
    val modelFileName: String,
    val modelSizeMb: Double,
    val deviceSpecs: DeviceSpecSnapshot,
    val startChecklist: EnvironmentChecklist,
    val warmupRuns: Int,
    val timedRuns: Int,
    val accuracyPercent: Double,
    val latencyStats: DescriptiveStats,
    val idlePssRamMb: Double,
    val peakPssRamMb: Double,
    val ramDeltaOverIdleMb: Double,
    val idleNativePssMb: Double,
    val peakNativePssMb: Double,
    val nativeRamDeltaMb: Double,
    val idleCurrentMa: Double,
    val meanBatteryCurrentMa: Double,
    val peakBatteryCurrentMa: Double,
    val sustainedPowerWindowSec: Int,
    val sustainedPowerSampleCount: Int,
    val sustainedInferenceCount: Int,
    val startTempC: Double,
    val endTempC: Double,
    val csvFile: File,
    val summaryJsonFile: File
)

class BenchmarkRunner(private val context: Context) {

    private val telemetry = DeviceTelemetryCollector(context)

    /**
     * Test T12: Verifies exact Top-1 and softmax parity between Python TFLite (Phase 1)
     * and Android Kotlin DiseaseClassifier on the 10 locked golden test images.
     * Floating-point models (FP32/FP16) require 10/10 Top-1 + max softmax diff < 1e-3.
     * INT8 models require 10/10 Top-1 agreement (cross-ISA ARM64 NEON vs x86_64 integer
     * requantization rounding can shift softmax probabilities while preserving argmax).
     */
    suspend fun runGoldenParityTest(modelFileName: String): GoldenParityResult =
        withContext(Dispatchers.Default) {
            val expectedJsonStr = context.assets
                .open("golden_test_pack/golden_expected_outputs.json")
                .bufferedReader()
                .use { it.readText() }
            val root = JSONObject(expectedJsonStr)
            if (!root.has(modelFileName)) {
                return@withContext GoldenParityResult(
                    modelFileName = modelFileName,
                    totalImages = 0,
                    top1Matches = 0,
                    maxAbsProbDiff = Float.NaN,
                    passed = false,
                    details = "No expected outputs found for $modelFileName in golden_expected_outputs.json"
                )
            }

            val items: JSONArray = root.getJSONArray(modelFileName)
            var matches = 0
            var maxDiff = 0f
            val mismatches = mutableListOf<String>()

            DiseaseClassifier(context, modelFileName, numThreads = 4).use { classifier ->
                for (i in 0 until items.length()) {
                    val obj = items.getJSONObject(i)
                    val fileName = obj.getString("filename")
                    val expectedPred = obj.getInt("pred_label_idx")
                    val expectedProbsJson = obj.getJSONArray("probs")

                    val bitmap = decodeAssetBitmap("golden_test_pack/$fileName")
                    val result = classifier.classify(bitmap)
                    bitmap.recycle()

                    if (result.topClassIndex == expectedPred) {
                        matches++
                    } else {
                        mismatches.add("$fileName: py=$expectedPred vs android=${result.topClassIndex}")
                    }

                    for (c in 0 until expectedProbsJson.length()) {
                        val diff = abs(result.probabilities[c] - expectedProbsJson.getDouble(c).toFloat())
                        if (diff > maxDiff) maxDiff = diff
                    }
                }
            }

            val isInt8 = modelFileName.contains("int8", ignoreCase = true)
            val passed = if (isInt8) {
                matches == items.length()
            } else {
                matches == items.length() && maxDiff < 1e-3f
            }
            val details = when {
                passed && isInt8 ->
                    "PASS (INT8 Top-1): $matches/${items.length()} Top-1 matches (cross-ISA ARM64 vs x86_64 rounding diff = %.6f)".format(Locale.US, maxDiff)
                passed ->
                    "PASS: $matches/${items.length()} Top-1 matches, max softmax diff = %.6f".format(Locale.US, maxDiff)
                else ->
                    "FAIL: $matches/${items.length()} matches, max diff = %.6f. ${mismatches.joinToString("; ")}".format(Locale.US, maxDiff)
            }

            GoldenParityResult(
                modelFileName = modelFileName,
                totalImages = items.length(),
                top1Matches = matches,
                maxAbsProbDiff = maxDiff,
                passed = passed,
                details = details
            )
        }

    /**
     * Tests T13-T15 & Table 4.5: Controlled 100-image sequential on-device profiling loop
     * followed by a 15-second sustained inference power-sampling window so Samsung fuel gauges
     * refresh cleanly even for sub-10 ms models like MobileNetV3-Small.
     */
    suspend fun runTable43Benchmark(
        modelFileName: String,
        warmupRuns: Int = 10,
        powerWindowSeconds: Int = 15,
        onProgress: (current: Int, total: Int, status: String) -> Unit
    ): BenchmarkSummary = withContext(Dispatchers.Default) {
        // 1. Capture Idle Baseline BEFORE loading TFLite model (Test T15)
        System.gc()
        val deviceSpecs = telemetry.readDeviceSpecs()
        val startChecklist = telemetry.readEnvironmentChecklist()
        val idleMem = telemetry.readMemorySnapshot()
        val idleBattery = telemetry.readBatterySnapshot()

        // 2. Load 100-image stratified unseen test manifest
        val manifestLines = context.assets
            .open("benchmark_manifest.csv")
            .bufferedReader()
            .useLines { it.drop(1).filter { line -> line.isNotBlank() }.toList() }

        data class BenchEntry(val filename: String, val className: String, val labelIdx: Int)
        val entries = manifestLines.map { line ->
            val parts = line.split(",")
            BenchEntry(
                filename = parts[0].trim(),
                className = parts[1].trim(),
                labelIdx = parts[2].trim().toInt()
            )
        }
        val totalTimed = entries.size
        require(totalTimed > 0) { "benchmark_manifest.csv is empty" }
        val totalProgressSteps = totalTimed + powerWindowSeconds

        val latencies = DoubleArray(totalTimed)
        var peakPssMb = idleMem.totalPssMb
        var peakNativePssMb = idleMem.nativePssMb
        var correctCount = 0

        val csvBuilder = StringBuilder()
        csvBuilder.appendLine(
            "run_idx,filename,true_label_idx,pred_label_idx,correct,confidence,latency_ms,pss_ram_mb,native_pss_mb,raw_current_now,current_ma,battery_pct,battery_temp_c"
        )

        DiseaseClassifier(context, modelFileName, numThreads = 4).use { classifier ->
            // 3. Untimed warmup loop (Test T13)
            onProgress(0, totalProgressSteps, "Running $warmupRuns warmup inferences...")
            val warmupBitmap = decodeAssetBitmap("benchmark_images/${entries[0].filename}")
            repeat(warmupRuns) {
                classifier.classify(warmupBitmap)
            }
            warmupBitmap.recycle()

            // 4. Timed 100-image sequential inference loop (Latency, Accuracy, PSS RAM)
            for (i in 0 until totalTimed) {
                val item = entries[i]
                val bitmap = decodeAssetBitmap("benchmark_images/${item.filename}")
                val res = classifier.classify(bitmap)
                bitmap.recycle()

                val mem = telemetry.readMemorySnapshot()
                val bat = telemetry.readBatterySnapshot()

                if (mem.totalPssMb > peakPssMb) peakPssMb = mem.totalPssMb
                if (mem.nativePssMb > peakNativePssMb) peakNativePssMb = mem.nativePssMb
                latencies[i] = res.latencyMs
                val isCorrect = if (res.topClassIndex == item.labelIdx) 1 else 0
                correctCount += isCorrect

                csvBuilder.appendLine(
                    String.format(
                        Locale.US,
                        "%d,%s,%d,%d,%d,%.6f,%.4f,%.3f,%.3f,%d,%.3f,%d,%.1f",
                        i,
                        item.filename,
                        item.labelIdx,
                        res.topClassIndex,
                        isCorrect,
                        res.confidence,
                        res.latencyMs,
                        mem.totalPssMb,
                        mem.nativePssMb,
                        bat.rawCurrentNow,
                        bat.currentMa,
                        bat.batteryPercent,
                        bat.tempCelsius
                    )
                )

                if ((i + 1) % 5 == 0 || i + 1 == totalTimed) {
                    onProgress(
                        i + 1,
                        totalProgressSteps,
                        "Latency ${i + 1}/$totalTimed (${String.format(Locale.US, "%.2f", res.latencyMs)} ms)"
                    )
                }
            }

            // 5. Sustained 15-second active inference window for steady-state battery current (mA)
            val powerBitmap = decodeAssetBitmap("benchmark_images/${entries[0].filename}")
            val sustainedMaAll = mutableListOf<Double>()
            val sustainedRawAll = mutableListOf<Int>()
            val powerStartMs = SystemClock.elapsedRealtime()
            var lastSampleMs = powerStartMs - 1_000L
            var sustainedInferences = 0
            val powerDurationMs = powerWindowSeconds * 1_000L

            while (SystemClock.elapsedRealtime() - powerStartMs < powerDurationMs) {
                classifier.classify(powerBitmap)
                sustainedInferences++
                val nowMs = SystemClock.elapsedRealtime()
                if (nowMs - lastSampleMs >= 1_000L) {
                    lastSampleMs = nowMs
                    val bat = telemetry.readBatterySnapshot()
                    sustainedRawAll.add(bat.rawCurrentNow)
                    sustainedMaAll.add(bat.currentMa)
                    val secElapsed = ((nowMs - powerStartMs) / 1_000L).toInt().coerceAtMost(powerWindowSeconds)
                    onProgress(
                        totalTimed + secElapsed,
                        totalProgressSteps,
                        "Power sampling ${secElapsed}/${powerWindowSeconds}s (${String.format(Locale.US, "%.1f", bat.currentMa)} mA)"
                    )
                }
            }
            powerBitmap.recycle()

            val endBattery = telemetry.readBatterySnapshot()
            val latStats = PixelBufferUtils.computeDescriptiveStats(latencies)
            val validCurrentSamples = sustainedMaAll.filter { it > 0.0 }.ifEmpty { sustainedMaAll }
            val meanCurrentMa = if (validCurrentSamples.isNotEmpty()) validCurrentSamples.average() else 0.0
            val peakCurrentMa = validCurrentSamples.maxOrNull() ?: 0.0
            val accuracyPct = (correctCount.toDouble() / totalTimed.toDouble()) * 100.0
            val ramDelta = (peakPssMb - idleMem.totalPssMb).coerceAtLeast(0.0)
            val nativeRamDelta = (peakNativePssMb - idleMem.nativePssMb).coerceAtLeast(0.0)

            // 6. Persist CSV & Summary JSON to app-external thesis_telemetry folder
            val outDir = (
                context.getExternalFilesDir("thesis_telemetry")
                    ?: File(context.filesDir, "thesis_telemetry")
                ).apply { mkdirs() }
            val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
            val modelSlug = modelFileName.removeSuffix(".tflite")
            val csvFile = File(outDir, "telemetry_${modelSlug}_${stamp}_per_image.csv")
            val jsonFile = File(outDir, "telemetry_${modelSlug}_${stamp}_summary.json")

            csvFile.writeText(csvBuilder.toString())

            val summaryJson = JSONObject().apply {
                put("model_file", modelFileName)
                put("model_size_mb", classifier.modelSizeMb)
                put("timestamp", stamp)
                put("device", JSONObject().apply {
                    put("manufacturer", deviceSpecs.manufacturer)
                    put("model", deviceSpecs.model)
                    put("device_code", deviceSpecs.deviceCode)
                    put("hardware", deviceSpecs.hardware)
                    put("android_version", deviceSpecs.androidVersion)
                    put("sdk_int", deviceSpecs.sdkInt)
                    put("abi", deviceSpecs.primaryAbi)
                    put("total_ram_gb", deviceSpecs.totalRamGb)
                })
                put("environment_control", JSONObject().apply {
                    put("airplane_mode_on", startChecklist.airplaneModeOn)
                    put("start_battery_pct", startChecklist.batteryPercent)
                    put("end_battery_pct", endBattery.batteryPercent)
                    put("is_charging", startChecklist.isCharging)
                    put("screen_brightness_pct", startChecklist.screenBrightnessPercent)
                    put("start_temp_c", startChecklist.batteryTempCelsius)
                    put("end_temp_c", endBattery.tempCelsius)
                })
                put("benchmark", JSONObject().apply {
                    put("warmup_runs", warmupRuns)
                    put("timed_runs", totalTimed)
                    put("accuracy_pct_100_pack", accuracyPct)
                    put("latency_mean_ms", latStats.mean)
                    put("latency_sd_ms", latStats.sd)
                    put("latency_median_ms", latStats.median)
                    put("latency_p95_ms", latStats.p95)
                    put("latency_ci95_low_ms", latStats.ci95Low)
                    put("latency_ci95_high_ms", latStats.ci95High)
                    put("latency_cv_pct", latStats.cvPercent)
                    put("idle_pss_ram_mb", idleMem.totalPssMb)
                    put("peak_pss_ram_mb", peakPssMb)
                    put("ram_delta_over_idle_mb", ramDelta)
                    put("idle_native_pss_mb", idleMem.nativePssMb)
                    put("peak_native_pss_mb", peakNativePssMb)
                    put("native_ram_delta_mb", nativeRamDelta)
                    put("idle_current_ma", idleBattery.currentMa)
                    put("sustained_power_window_sec", powerWindowSeconds)
                    put("sustained_inference_count", sustainedInferences)
                    put("sustained_nonzero_sample_count", validCurrentSamples.size)
                    put("mean_battery_current_ma", meanCurrentMa)
                    put("peak_battery_current_ma", peakCurrentMa)
                    put("sustained_raw_current_samples", JSONArray(sustainedRawAll))
                    put("sustained_ma_samples", JSONArray(sustainedMaAll))
                })
            }
            jsonFile.writeText(summaryJson.toString(2))

            return@withContext BenchmarkSummary(
                modelFileName = modelFileName,
                modelSizeMb = classifier.modelSizeMb,
                deviceSpecs = deviceSpecs,
                startChecklist = startChecklist,
                warmupRuns = warmupRuns,
                timedRuns = totalTimed,
                accuracyPercent = accuracyPct,
                latencyStats = latStats,
                idlePssRamMb = idleMem.totalPssMb,
                peakPssRamMb = peakPssMb,
                ramDeltaOverIdleMb = ramDelta,
                idleNativePssMb = idleMem.nativePssMb,
                peakNativePssMb = peakNativePssMb,
                nativeRamDeltaMb = nativeRamDelta,
                idleCurrentMa = idleBattery.currentMa,
                meanBatteryCurrentMa = meanCurrentMa,
                peakBatteryCurrentMa = peakCurrentMa,
                sustainedPowerWindowSec = powerWindowSeconds,
                sustainedPowerSampleCount = validCurrentSamples.size,
                sustainedInferenceCount = sustainedInferences,
                startTempC = startChecklist.batteryTempCelsius,
                endTempC = endBattery.tempCelsius,
                csvFile = csvFile,
                summaryJsonFile = jsonFile
            )
        }
    }

    private fun decodeAssetBitmap(assetPath: String): Bitmap {
        val opts = BitmapFactory.Options().apply {
            inScaled = false
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        return context.assets.open(assetPath).use { stream ->
            requireNotNull(BitmapFactory.decodeStream(stream, null, opts)) {
                "Failed to decode bitmap at assets/$assetPath"
            }
        }
    }
}
