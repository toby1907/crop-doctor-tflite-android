package com.toby1907.cropdoctor.benchmark

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.Debug
import android.provider.Settings
import com.toby1907.cropdoctor.ml.PixelBufferUtils

data class DeviceSpecSnapshot(
    val manufacturer: String,
    val model: String,
    val deviceCode: String,
    val hardware: String,
    val androidVersion: String,
    val sdkInt: Int,
    val primaryAbi: String,
    val totalRamGb: Double
)

data class EnvironmentChecklist(
    val airplaneModeOn: Boolean,
    val batteryPercent: Int,
    val isCharging: Boolean,
    val batteryTempCelsius: Double,
    val screenBrightnessPercent: Int
) {
    val meetsBatteryTarget: Boolean get() = batteryPercent >= 80
    val isReadyForControlledRun: Boolean get() = airplaneModeOn && meetsBatteryTarget && !isCharging
}

data class MemorySnapshot(
    val totalPssMb: Double,
    val nativePssMb: Double,
    val dalvikPssMb: Double
)

data class BatterySnapshot(
    val rawCurrentNow: Int,
    val currentMa: Double,
    val batteryPercent: Int,
    val tempCelsius: Double,
    val isCharging: Boolean
)

class DeviceTelemetryCollector(private val context: Context) {

    private val batteryManager =
        context.getSystemService(Context.BATTERY_SERVICE) as BatteryManager
    private val activityManager =
        context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager

    fun readDeviceSpecs(): DeviceSpecSnapshot {
        val memInfo = ActivityManager.MemoryInfo()
        activityManager.getMemoryInfo(memInfo)
        val totalRamGb = memInfo.totalMem.toDouble() / (1024.0 * 1024.0 * 1024.0)
        return DeviceSpecSnapshot(
            manufacturer = Build.MANUFACTURER,
            model = Build.MODEL,
            deviceCode = Build.DEVICE,
            hardware = Build.HARDWARE,
            androidVersion = Build.VERSION.RELEASE,
            sdkInt = Build.VERSION.SDK_INT,
            primaryAbi = Build.SUPPORTED_ABIS.firstOrNull() ?: "unknown",
            totalRamGb = totalRamGb
        )
    }

    fun readEnvironmentChecklist(): EnvironmentChecklist {
        val airplane = Settings.Global.getInt(
            context.contentResolver,
            Settings.Global.AIRPLANE_MODE_ON,
            0
        ) == 1
        val brightnessRaw = Settings.System.getInt(
            context.contentResolver,
            Settings.System.SCREEN_BRIGHTNESS,
            128
        )
        val brightnessPct = ((brightnessRaw / 255.0) * 100.0).toInt().coerceIn(0, 100)
        val battery = readBatterySnapshot()
        return EnvironmentChecklist(
            airplaneModeOn = airplane,
            batteryPercent = battery.batteryPercent,
            isCharging = battery.isCharging,
            batteryTempCelsius = battery.tempCelsius,
            screenBrightnessPercent = brightnessPct
        )
    }

    fun readMemorySnapshot(): MemorySnapshot {
        val memInfo = Debug.MemoryInfo()
        Debug.getMemoryInfo(memInfo)
        return MemorySnapshot(
            totalPssMb = memInfo.totalPss / 1024.0,
            nativePssMb = memInfo.nativePss / 1024.0,
            dalvikPssMb = memInfo.dalvikPss / 1024.0
        )
    }

    fun readBatterySnapshot(): BatterySnapshot {
        val rawCurrent = batteryManager.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW)
        val currentMa = PixelBufferUtils.normalizeBatteryCurrentToMa(rawCurrent)
        val intent = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val level = intent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val scale = intent?.getIntExtra(BatteryManager.EXTRA_SCALE, 100) ?: 100
        val pct = if (level >= 0 && scale > 0) (level * 100) / scale else -1
        val tempTenths = intent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) ?: 0
        val status = intent?.getIntExtra(BatteryManager.EXTRA_STATUS, -1) ?: -1
        val isCharging = status == BatteryManager.BATTERY_STATUS_CHARGING ||
            status == BatteryManager.BATTERY_STATUS_FULL

        return BatterySnapshot(
            rawCurrentNow = rawCurrent,
            currentMa = currentMa,
            batteryPercent = pct,
            tempCelsius = tempTenths / 10.0,
            isCharging = isCharging
        )
    }
}
