package com.toby1907.cropdoctor.ui

import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.os.Build
import android.provider.MediaStore
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ExposedDropdownMenuBox
import androidx.compose.material3.ExposedDropdownMenuDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.MenuAnchorType
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Tab
import androidx.compose.material3.TabRow
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.core.content.FileProvider
import com.toby1907.cropdoctor.benchmark.BenchmarkRunner
import com.toby1907.cropdoctor.benchmark.BenchmarkSummary
import com.toby1907.cropdoctor.benchmark.DeviceTelemetryCollector
import com.toby1907.cropdoctor.benchmark.GoldenParityResult
import com.toby1907.cropdoctor.ml.DiseaseClassifier
import com.toby1907.cropdoctor.ml.InferenceResult
import com.toby1907.cropdoctor.ml.PixelBufferUtils
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.Locale

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun CropDoctorScreen() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val availableModels = remember { DiseaseClassifier.listAvailableModels(context) }
    var selectedModel by remember { mutableStateOf(availableModels.firstOrNull().orEmpty()) }
    var selectedTab by remember { mutableIntStateOf(0) }
    val tabs = listOf("Diagnose", "Benchmark", "Parity (T12)")

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Column {
                        Text("CropDoctor Offline TFLite", fontWeight = FontWeight.Bold)
                        Text(
                            "100% On-Device • Maize & Tomato (14 Classes)",
                            style = MaterialTheme.typography.labelSmall
                        )
                    }
                },
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = MaterialTheme.colorScheme.primary,
                    titleContentColor = MaterialTheme.colorScheme.onPrimary
                )
            )
        }
    ) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
        ) {
            TabRow(selectedTabIndex = selectedTab) {
                tabs.forEachIndexed { idx, title ->
                    Tab(
                        selected = selectedTab == idx,
                        onClick = { selectedTab = idx },
                        text = { Text(title) }
                    )
                }
            }

            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .verticalScroll(rememberScrollState())
                    .padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                ModelSelectorCard(
                    models = availableModels,
                    selectedModel = selectedModel,
                    onSelect = { selectedModel = it }
                )

                when (selectedTab) {
                    0 -> DiagnoseTab(context = context, selectedModel = selectedModel, scope = scope)
                    1 -> BenchmarkTab(context = context, selectedModel = selectedModel, scope = scope)
                    2 -> ParityTab(context = context, models = availableModels, scope = scope)
                }
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun ModelSelectorCard(
    models: List<String>,
    selectedModel: String,
    onSelect: (String) -> Unit
) {
    var expanded by remember { mutableStateOf(false) }

    Card(modifier = Modifier.fillMaxWidth()) {
        Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text("Active TFLite Binary", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.SemiBold)
            if (models.isEmpty()) {
                Text(
                    "No .tflite models found in app/src/main/assets/models/. Unzip android_assets_bundle.zip from Phase 1 Colab into app/src/main/assets/ and rebuild.",
                    color = MaterialTheme.colorScheme.error,
                    style = MaterialTheme.typography.bodySmall
                )
            } else {
                ExposedDropdownMenuBox(
                    expanded = expanded,
                    onExpandedChange = { expanded = !expanded }
                ) {
                    OutlinedTextField(
                        value = selectedModel,
                        onValueChange = {},
                        readOnly = true,
                        modifier = Modifier
                            .menuAnchor(MenuAnchorType.PrimaryNotEditable)
                            .fillMaxWidth(),
                        trailingIcon = { ExposedDropdownMenuDefaults.TrailingIcon(expanded = expanded) }
                    )
                    ExposedDropdownMenu(
                        expanded = expanded,
                        onDismissRequest = { expanded = false }
                    ) {
                        models.forEach { modelName ->
                            DropdownMenuItem(
                                text = { Text(modelName) },
                                onClick = {
                                    onSelect(modelName)
                                    expanded = false
                                }
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun DiagnoseTab(
    context: Context,
    selectedModel: String,
    scope: kotlinx.coroutines.CoroutineScope
) {
    var pickedBitmap by remember { mutableStateOf<Bitmap?>(null) }
    var inferenceResult by remember { mutableStateOf<InferenceResult?>(null) }
    var errorMsg by remember { mutableStateOf<String?>(null) }
    var isRunning by remember { mutableStateOf(false) }

    val picker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickVisualMedia()
    ) { uri ->
        if (uri == null || selectedModel.isBlank()) return@rememberLauncherForActivityResult
        scope.launch {
            isRunning = true
            errorMsg = null
            try {
                val bmp = withContext(Dispatchers.IO) {
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                        val src = ImageDecoder.createSource(context.contentResolver, uri)
                        ImageDecoder.decodeBitmap(src) { decoder, _, _ ->
                            decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                            decoder.isMutableRequired = true
                        }
                    } else {
                        @Suppress("DEPRECATION")
                        MediaStore.Images.Media.getBitmap(context.contentResolver, uri)
                    }
                }
                pickedBitmap = bmp
                val res = withContext(Dispatchers.Default) {
                    DiseaseClassifier(context, selectedModel, numThreads = 4).use { it.classify(bmp) }
                }
                inferenceResult = res
            } catch (e: Exception) {
                errorMsg = e.message ?: "Inference failed"
            } finally {
                isRunning = false
            }
        }
    }

    Button(
        onClick = {
            picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
        },
        enabled = selectedModel.isNotBlank() && !isRunning,
        modifier = Modifier.fillMaxWidth()
    ) {
        Text(if (isRunning) "Running On-Device Inference..." else "Select Leaf Image for Offline Diagnosis")
    }

    errorMsg?.let { Text(it, color = MaterialTheme.colorScheme.error) }

    pickedBitmap?.let { bmp ->
        Card(modifier = Modifier.fillMaxWidth()) {
            Image(
                bitmap = bmp.asImageBitmap(),
                contentDescription = "Selected leaf image",
                modifier = Modifier
                    .fillMaxWidth()
                    .height(240.dp),
                contentScale = ContentScale.Crop
            )
        }
    }

    inferenceResult?.let { res ->
        Card(
            modifier = Modifier.fillMaxWidth(),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.primaryContainer)
        ) {
            Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Text("Prediction", style = MaterialTheme.typography.labelMedium)
                Text(
                    PixelBufferUtils.formatClassName(res.topClassName),
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.Bold
                )
                Text(
                    String.format(
                        Locale.US,
                        "Confidence: %.2f%%   |   Latency: %.2f ms (4 CPU threads)",
                        res.confidence * 100f,
                        res.latencyMs
                    ),
                    style = MaterialTheme.typography.bodyMedium
                )
            }
        }
    }
}

@Composable
private fun BenchmarkTab(
    context: Context,
    selectedModel: String,
    scope: kotlinx.coroutines.CoroutineScope
) {
    val telemetry = remember { DeviceTelemetryCollector(context) }
    val runner = remember { BenchmarkRunner(context) }

    var deviceSpecs by remember { mutableStateOf(telemetry.readDeviceSpecs()) }
    var checklist by remember { mutableStateOf(telemetry.readEnvironmentChecklist()) }
    var isRunning by remember { mutableStateOf(false) }
    var progressText by remember { mutableStateOf("Idle") }
    var progressFraction by remember { mutableStateOf(0f) }
    var lastSummary by remember { mutableStateOf<BenchmarkSummary?>(null) }
    var errorMsg by remember { mutableStateOf<String?>(null) }

    Card(modifier = Modifier.fillMaxWidth()) {
        Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Text("Controlled Profiling Checklist (Test T14)", fontWeight = FontWeight.SemiBold)
                OutlinedButton(onClick = {
                    deviceSpecs = telemetry.readDeviceSpecs()
                    checklist = telemetry.readEnvironmentChecklist()
                }) {
                    Text("Refresh")
                }
            }
            Text(
                String.format(
                    Locale.US,
                    "Device: %s %s (%s) | %.2f GB RAM | Android %s (%s)",
                    deviceSpecs.manufacturer,
                    deviceSpecs.model,
                    deviceSpecs.hardware,
                    deviceSpecs.totalRamGb,
                    deviceSpecs.androidVersion,
                    deviceSpecs.primaryAbi
                ),
                style = MaterialTheme.typography.bodySmall
            )
            HorizontalDivider()
            ChecklistRow("Airplane Mode ON", checklist.airplaneModeOn)
            ChecklistRow("Battery >= 80% (${checklist.batteryPercent}%)", checklist.meetsBatteryTarget)
            ChecklistRow("Unplugged from Charger", !checklist.isCharging)
            if (checklist.isCharging) {
                Text(
                    "WARNING: USB charger detected! Unplug cable (and turn Wi-Fi OFF) before running so BatteryManager measures real discharge current (mA) instead of 0 mA.",
                    color = MaterialTheme.colorScheme.error,
                    style = MaterialTheme.typography.bodySmall,
                    fontWeight = FontWeight.SemiBold
                )
            }
            Text(
                String.format(
                    Locale.US,
                    "Battery Temp: %.1f °C | Screen Brightness: %d%% (target ~50%%)",
                    checklist.batteryTempCelsius,
                    checklist.screenBrightnessPercent
                ),
                style = MaterialTheme.typography.bodySmall
            )
        }
    }

    Button(
        onClick = {
            if (selectedModel.isBlank()) return@Button
            scope.launch {
                isRunning = true
                errorMsg = null
                progressFraction = 0f
                progressText = "Initializing benchmark..."
                try {
                    val summary = runner.runTable43Benchmark(
                        modelFileName = selectedModel,
                        warmupRuns = 10,
                        powerWindowSeconds = 15
                    ) { curr, total, msg ->
                        progressFraction = if (total > 0) curr.toFloat() / total.toFloat() else 0f
                        progressText = msg
                    }
                    lastSummary = summary
                    checklist = telemetry.readEnvironmentChecklist()
                    progressText = "Completed & saved telemetry CSV + Summary JSON."
                } catch (e: Exception) {
                    errorMsg = e.message ?: "Benchmark failed"
                } finally {
                    isRunning = false
                }
            }
        },
        enabled = selectedModel.isNotBlank() && !isRunning,
        modifier = Modifier.fillMaxWidth()
    ) {
        Text(if (isRunning) "Profiling Latency + 15s Power..." else "Run 100-Image + 15s Power Benchmark")
    }

    if (isRunning || progressFraction > 0f) {
        LinearProgressIndicator(progress = { progressFraction }, modifier = Modifier.fillMaxWidth())
        Text(progressText, style = MaterialTheme.typography.bodySmall)
    }

    errorMsg?.let { Text(it, color = MaterialTheme.colorScheme.error) }

    lastSummary?.let { s ->
        Card(modifier = Modifier.fillMaxWidth()) {
            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text("Table 4.5 Summary — ${s.modelFileName}", fontWeight = FontWeight.Bold)
                Text(String.format(Locale.US, "Model Size: %.2f MB", s.modelSizeMb))
                Text(String.format(Locale.US, "100-Image Accuracy: %.2f%%", s.accuracyPercent))
                Text(
                    String.format(
                        Locale.US,
                        "Latency (μ ± σ): %.2f ± %.2f ms (Median %.2f, P95 %.2f, CV %.1f%%)",
                        s.latencyStats.mean,
                        s.latencyStats.sd,
                        s.latencyStats.median,
                        s.latencyStats.p95,
                        s.latencyStats.cvPercent
                    )
                )
                Text(
                    String.format(
                        Locale.US,
                        "95%% CI: [%.2f, %.2f] ms",
                        s.latencyStats.ci95Low,
                        s.latencyStats.ci95High
                    )
                )
                Text(
                    String.format(
                        Locale.US,
                        "Native TFLite PSS: Peak %.2f MB (Idle %.2f MB, Δ +%.2f MB)",
                        s.peakNativePssMb,
                        s.idleNativePssMb,
                        s.nativeRamDeltaMb
                    )
                )
                Text(
                    String.format(
                        Locale.US,
                        "Total App PSS: Peak %.2f MB (Idle %.2f MB, Δ +%.2f MB)",
                        s.peakPssRamMb,
                        s.idlePssRamMb,
                        s.ramDeltaOverIdleMb
                    )
                )
                Text(
                    String.format(
                        Locale.US,
                        "Battery Current (%ds sustained, %d runs): Mean %.2f mA (Peak %.2f mA, Idle %.2f mA)",
                        s.sustainedPowerWindowSec,
                        s.sustainedInferenceCount,
                        s.meanBatteryCurrentMa,
                        s.peakBatteryCurrentMa,
                        s.idleCurrentMa
                    )
                )
                Text(
                    String.format(Locale.US, "Temperature: %.1f °C → %.1f °C", s.startTempC, s.endTempC)
                )
                Spacer(Modifier.height(6.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(onClick = { shareTelemetryFile(context, s.csvFile, "text/csv") }) {
                        Text("Share CSV")
                    }
                    OutlinedButton(onClick = { shareTelemetryFile(context, s.summaryJsonFile, "application/json") }) {
                        Text("Share Summary JSON")
                    }
                }
            }
        }
    }
}

@Composable
private fun ParityTab(
    context: Context,
    models: List<String>,
    scope: kotlinx.coroutines.CoroutineScope
) {
    val runner = remember { BenchmarkRunner(context) }
    var isRunning by remember { mutableStateOf(false) }
    var results by remember { mutableStateOf<List<GoldenParityResult>>(emptyList()) }
    var errorMsg by remember { mutableStateOf<String?>(null) }

    Text(
        "Test T12 verifies Android Kotlin vs Python TFLite parity on 10 locked images (FP32/FP16: 10/10 Top-1 & max diff < 0.001; INT8: 10/10 Top-1 agreement accounting for cross-ISA ARM64 vs x86_64 integer rounding).",
        style = MaterialTheme.typography.bodySmall
    )

    Button(
        onClick = {
            scope.launch {
                isRunning = true
                errorMsg = null
                val out = mutableListOf<GoldenParityResult>()
                try {
                    for (m in models) {
                        out.add(runner.runGoldenParityTest(m))
                    }
                    results = out
                } catch (e: Exception) {
                    errorMsg = e.message ?: "Parity test failed"
                } finally {
                    isRunning = false
                }
            }
        },
        enabled = models.isNotEmpty() && !isRunning,
        modifier = Modifier.fillMaxWidth()
    ) {
        Text(if (isRunning) "Checking Golden Parity..." else "Run Golden-Image Parity Test (All Models)")
    }

    errorMsg?.let { Text(it, color = MaterialTheme.colorScheme.error) }

    results.forEach { r ->
        Card(
            modifier = Modifier.fillMaxWidth(),
            colors = CardDefaults.cardColors(
                containerColor = if (r.passed) Color(0xFFE8F5E9) else Color(0xFFFFEBEE)
            )
        ) {
            Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text(
                    "${if (r.passed) "PASS" else "FAIL"} — ${r.modelFileName}",
                    fontWeight = FontWeight.Bold,
                    color = if (r.passed) Color(0xFF1B5E20) else Color(0xFFB71C1C)
                )
                Text(r.details, style = MaterialTheme.typography.bodySmall)
            }
        }
    }
}

@Composable
private fun ChecklistRow(label: String, ok: Boolean) {
    Text(
        text = "${if (ok) "[OK]" else "[CHECK]"} $label",
        color = if (ok) Color(0xFF1B5E20) else Color(0xFFE65100),
        style = MaterialTheme.typography.bodySmall,
        fontWeight = FontWeight.Medium
    )
}

private fun shareTelemetryFile(context: Context, file: File, mimeType: String) {
    val uri = FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
    val intent = Intent(Intent.ACTION_SEND).apply {
        type = mimeType
        putExtra(Intent.EXTRA_STREAM, uri)
        addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
    }
    context.startActivity(Intent.createChooser(intent, "Export Thesis Telemetry"))
}
