plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.kotlin.compose)
}

android {
    namespace = "com.toby1907.cropdoctor"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.toby1907.cropdoctor"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "1.0.0-thesis"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    buildFeatures {
        compose = true
    }

    // Critical: Prevent AAPT from compressing .tflite flatbuffers so FileChannel.map() works directly
    androidResources {
        noCompress += "tflite"
    }
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.lifecycle.runtime.ktx)
    implementation(libs.androidx.activity.compose)
    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.ui)
    implementation(libs.androidx.ui.graphics)
    implementation(libs.androidx.ui.tooling.preview)
    implementation(libs.androidx.material3)
    implementation(libs.androidx.material.icons.extended)
    implementation(libs.kotlinx.coroutines.android)

    // Core TFLite runtime ONLY (deliberately excludes tensorflow-lite-support to prevent AGP 8+ namespace collisions)
    implementation(libs.tensorflow.lite)

    testImplementation(libs.junit)
    debugImplementation(libs.androidx.ui.tooling)
}
