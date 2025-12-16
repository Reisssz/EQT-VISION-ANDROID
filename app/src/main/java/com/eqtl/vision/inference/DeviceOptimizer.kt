package com.eqtl.vision.inference

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import com.eqtl.vision.model.DeviceConfig
import com.eqtl.vision.model.DeviceTier
import java.io.RandomAccessFile

/**
 * Otimizador de configurações baseado nas capacidades do dispositivo
 */
class DeviceOptimizer(private val context: Context) {
    
    companion object {
        // Thresholds para classificação de dispositivo
        private const val HIGH_END_RAM_GB = 6.0
        private const val MID_END_RAM_GB = 4.0
        
        private const val HIGH_END_CORES = 8
        private const val MID_END_CORES = 6
        
        // Configurações predefinidas
        private val LOW_END_CONFIG = DeviceConfig(
            tier = DeviceTier.LOW_END,
            targetFps = 3,
            inputSize = 416,
            useGPU = false,
            skipFrames = 15,
            numThreads = 2
        )
        
        private val MID_END_CONFIG = DeviceConfig(
            tier = DeviceTier.MID_END,
            targetFps = 5,
            inputSize = 640,
            useGPU = true,
            skipFrames = 8,
            numThreads = 4
        )
        
        private val HIGH_END_CONFIG = DeviceConfig(
            tier = DeviceTier.HIGH_END,
            targetFps = 10,
            inputSize = 640,
            useGPU = true,
            skipFrames = 3,
            numThreads = 4
        )
    }
    
    /**
     * Detecta a configuração ideal para o dispositivo atual
     */
    fun detectDeviceConfig(): DeviceConfig {
        val ramGB = getTotalRAMInGB()
        val cpuCores = getNumberOfCores()
        val isGpuCapable = checkGpuCapability()
        
        android.util.Log.d("DeviceOptimizer", 
            "Device info: RAM=${ramGB}GB, Cores=$cpuCores, GPU=$isGpuCapable")
        
        val tier = classifyDevice(ramGB, cpuCores)
        
        return when (tier) {
            DeviceTier.HIGH_END -> HIGH_END_CONFIG.copy(useGPU = isGpuCapable)
            DeviceTier.MID_END -> MID_END_CONFIG.copy(useGPU = isGpuCapable)
            DeviceTier.LOW_END -> LOW_END_CONFIG
        }
    }
    
    /**
     * Classifica o dispositivo baseado em RAM e CPU
     */
    private fun classifyDevice(ramGB: Double, cpuCores: Int): DeviceTier {
        // Score baseado em RAM (0-50 pontos)
        val ramScore = when {
            ramGB >= HIGH_END_RAM_GB -> 50
            ramGB >= MID_END_RAM_GB -> 30
            else -> 10
        }
        
        // Score baseado em CPU (0-50 pontos)
        val cpuScore = when {
            cpuCores >= HIGH_END_CORES -> 50
            cpuCores >= MID_END_CORES -> 30
            else -> 10
        }
        
        val totalScore = ramScore + cpuScore
        
        return when {
            totalScore >= 80 -> DeviceTier.HIGH_END
            totalScore >= 50 -> DeviceTier.MID_END
            else -> DeviceTier.LOW_END
        }
    }
    
    /**
     * Obtém a quantidade total de RAM em GB
     */
    private fun getTotalRAMInGB(): Double {
        val actManager = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val memInfo = ActivityManager.MemoryInfo()
        actManager.getMemoryInfo(memInfo)
        
        return memInfo.totalMem / (1024.0 * 1024.0 * 1024.0)
    }
    
    /**
     * Obtém o número de cores da CPU
     */
    private fun getNumberOfCores(): Int {
        return Runtime.getRuntime().availableProcessors()
    }
    
    /**
     * Verifica se o dispositivo suporta GPU para TFLite
     */
    private fun checkGpuCapability(): Boolean {
        // Verificar versão do Android (GPU Delegate requer API 24+)
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.N) {
            return false
        }
        
        // Verificar se é emulador (GPU geralmente não funciona bem)
        if (isEmulator()) {
            return false
        }
        
        // Lista de GPUs conhecidas com bom suporte
        val gpuInfo = getGpuInfo()
        val goodGpus = listOf("adreno", "mali", "powervr", "nvidia")
        
        return goodGpus.any { gpuInfo.lowercase().contains(it) }
    }
    
    /**
     * Verifica se está rodando em emulador
     */
    private fun isEmulator(): Boolean {
        return (Build.FINGERPRINT.startsWith("generic")
                || Build.FINGERPRINT.startsWith("unknown")
                || Build.MODEL.contains("google_sdk")
                || Build.MODEL.contains("Emulator")
                || Build.MODEL.contains("Android SDK built for x86")
                || Build.MANUFACTURER.contains("Genymotion")
                || Build.BRAND.startsWith("generic") && Build.DEVICE.startsWith("generic")
                || "google_sdk" == Build.PRODUCT)
    }
    
    /**
     * Obtém informações sobre a GPU
     */
    private fun getGpuInfo(): String {
        return try {
            Build.HARDWARE + " " + Build.BOARD
        } catch (e: Exception) {
            ""
        }
    }
    
    /**
     * Obtém a frequência máxima da CPU
     */
    @Suppress("unused")
    private fun getMaxCpuFrequency(): Long {
        return try {
            val reader = RandomAccessFile(
                "/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq", "r"
            )
            val line = reader.readLine()
            reader.close()
            line.toLong()
        } catch (e: Exception) {
            0L
        }
    }
    
    /**
     * Calcula o número ideal de threads baseado no dispositivo
     */
    fun getOptimalThreadCount(): Int {
        val cores = getNumberOfCores()
        
        // Usar metade dos cores para não sobrecarregar
        // Mínimo 2, máximo 4 para TFLite
        return (cores / 2).coerceIn(2, 4)
    }
    
    /**
     * Verifica memória disponível
     */
    fun getAvailableMemoryMB(): Long {
        val actManager = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val memInfo = ActivityManager.MemoryInfo()
        actManager.getMemoryInfo(memInfo)
        
        return memInfo.availMem / (1024 * 1024)
    }
    
    /**
     * Verifica se há memória suficiente para carregar os modelos
     */
    fun hasEnoughMemory(requiredMB: Long = 500): Boolean {
        return getAvailableMemoryMB() >= requiredMB
    }
    
    /**
     * Obtém string descritiva do dispositivo
     */
    fun getDeviceDescription(): String {
        val config = detectDeviceConfig()
        return "${Build.MANUFACTURER} ${Build.MODEL} - ${config.tier.name}"
    }
}
