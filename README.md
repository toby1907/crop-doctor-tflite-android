# CropDoctor TFLite — Offline Plant Disease Detection & On-Device Benchmark App

**MSc Computer Science Thesis Artifact** — Chrisland University, Abeokuta  
**Author:** Olaleye Paul Tobi (`PG/CLU/2025/0258`)  
**Target Reference Device:** Samsung Galaxy A52 4G (Snapdragon 720G, 4 GB RAM, Android 14)

## Architectural Highlights
- **100% Offline by Design:** No `INTERNET` permission in `AndroidManifest.xml`.
- **Zero-Dependency TFLite Core Pipeline:** Uses exclusively `org.tensorflow:tensorflow-lite:2.16.1` (no `tensorflow-lite-support`, avoiding AGP 8+ manifest namespace collisions) with `androidResources { noCompress += "tflite" }`.
- **Native Memory Mapping & Raw `[0, 255]` RGB Input:** Maps `.tflite` flatbuffers directly via `FileChannel.map` (`MappedByteBuffer`) and feeds raw `[0, 255]` float32 RGB `ByteBuffer`s (`numThreads = 4`) matching Keras `MobileNetV3Small` and `EfficientNetB0` internal rescaling layers.
- **Built-In Thesis Verification & Profiling:**
  - **Tab 1 (`Diagnose`):** Pick any leaf photo from device storage for real-time offline classification.
  - **Tab 2 (`Benchmark` — Table 4.3):** Verifies controlled environment conditions (Airplane Mode, Battery ≥ 80%, unplugged, temperature), records Idle PSS RAM & Battery Current, runs **10 untimed warmups + 100 timed sequential unseen test inferences** (`SystemClock.elapsedRealtimeNanos`), and exports per-image CSV + summary JSON logs.
  - **Tab 3 (`Parity (T12)`):** Runs the 10 locked golden test images and asserts **10/10 Top-1 agreement** and **max softmax diff < 1e-3** against Python TFLite outputs.

---

## Step-by-Step Usage (Phase 2 Profiling Protocol)

### 1. Import Assets from Phase 1 Colab Run
1. Run `PlantDisease_2x3_Benchmark_Verified.ipynb` on Google Colab (T4 GPU).
2. Download `PlantDisease_Thesis_Artifacts/android_assets_bundle.zip` from Google Drive.
3. Extract its `assets/` contents into `app/src/main/assets/` so you have:
   - `app/src/main/assets/labels.txt`
   - `app/src/main/assets/benchmark_manifest.csv`
   - `app/src/main/assets/models/*.tflite` (all 6 models)
   - `app/src/main/assets/benchmark_images/img_000.png .. img_099.png`
   - `app/src/main/assets/golden_test_pack/golden_00.png .. golden_09.png` & `golden_expected_outputs.json`

### 2. Build & Verify Golden-Image Parity (Test T12)
1. Open the project in **Android Studio**, sync Gradle, and install onto the **Samsung Galaxy A52 4G**.
2. Open the **Parity (T12)** tab and tap **Run Golden-Image Parity Test (All Models)**.
3. Confirm **`PASS`** (`10/10` Top-1 matches, max diff `< 0.001`) for all models before collecting telemetry.

### 3. Execute Controlled Profiling (Table 4.3)
Before each model run on the Samsung Galaxy A52 4G:
- Charge battery to **≥ 80%**, then **unplug USB cable** during battery current capture (or use Wireless ADB for Android Studio Memory Profiler).
- Enable **Airplane Mode**, close all background apps, fix screen brightness at **~50%**, and allow a **3-minute cool-down** between models.
- Select each `.tflite` model in the **Benchmark** tab and tap **Run 100-Image Table 4.3 Benchmark**.

### 4. Pull Exported Telemetry CSV & JSON Files
Tap **Share CSV / Share Summary JSON** in the app, or pull all logs via ADB:
```bash
adb pull /sdcard/Android/data/com.toby1907.cropdoctor/files/thesis_telemetry ./telemetry_results
```
