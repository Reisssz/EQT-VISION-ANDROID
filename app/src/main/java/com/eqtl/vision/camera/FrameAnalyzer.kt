package com.eqtl.vision.camera

import android.graphics.Bitmap
import android.util.Log
import androidx.camera.core.ImageProxy
import com.eqtl.vision.inference.TFLiteInferenceService
import com.eqtl.vision.model.InferenceResult
import com.eqtl.vision.utils.ImageUtils
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

/**
 * Analisador de frames da câmera para inferência em tempo real
 */
class FrameAnalyzer(
    private val inferenceService: TFLiteInferenceService,
    private val scope: CoroutineScope
) {
    
    companion object {
        private const val TAG = "FrameAnalyzer"
        private const val MIN_FRAME_INTERVAL_MS = 50L  // 20 FPS máximo
    }
    
    // Callbacks
    var onResultCallback: ((InferenceResult) -> Unit)? = null
    var onFpsCallback: ((Float) -> Unit)? = null
    var onErrorCallback: ((Exception) -> Unit)? = null
    
    // Estado
    private val isProcessing = AtomicBoolean(false)
    private val lastProcessTime = AtomicLong(0)
    private var currentJob: Job? = null
    
    // Métricas de FPS
    private val frameTimes = mutableListOf<Long>()
    private val maxFrameHistory = 30
    
    /**
     * Analisa um frame da câmera
     */
    fun analyzeFrame(imageProxy: ImageProxy) {
        // Verificar se já está processando
        if (isProcessing.get()) {
            imageProxy.close()
            return
        }
        
        // Verificar intervalo mínimo entre frames
        val now = System.currentTimeMillis()
        if (now - lastProcessTime.get() < MIN_FRAME_INTERVAL_MS) {
            imageProxy.close()
            return
        }
        
        isProcessing.set(true)
        lastProcessTime.set(now)
        
        currentJob = scope.launch {
            try {
                val startTime = System.currentTimeMillis()
                
                // Converter ImageProxy para Bitmap
                val bitmap = withContext(Dispatchers.Default) {
                    ImageUtils.imageProxyToBitmap(imageProxy)
                }
                
                if (bitmap == null) {
                    Log.w(TAG, "Failed to convert image to bitmap")
                    return@launch
                }
                
                // Executar inferência
                val result = withContext(Dispatchers.Default) {
                    inferenceService.runInference(bitmap)
                }
                
                // Reciclar bitmap
                if (!bitmap.isRecycled) {
                    bitmap.recycle()
                }
                
                // Atualizar métricas de FPS
                val frameTime = System.currentTimeMillis() - startTime
                updateFpsMetrics(frameTime)
                
                // Notificar resultado
                withContext(Dispatchers.Main) {
                    onResultCallback?.invoke(result)
                }
                
            } catch (e: Exception) {
                Log.e(TAG, "Error analyzing frame", e)
                withContext(Dispatchers.Main) {
                    onErrorCallback?.invoke(e)
                }
            } finally {
                imageProxy.close()
                isProcessing.set(false)
            }
        }
    }
    
    /**
     * Analisa um bitmap diretamente
     */
    suspend fun analyzeBitmap(bitmap: Bitmap): InferenceResult {
        return withContext(Dispatchers.Default) {
            val startTime = System.currentTimeMillis()
            
            val result = inferenceService.runInference(bitmap)
            
            val frameTime = System.currentTimeMillis() - startTime
            updateFpsMetrics(frameTime)
            
            result
        }
    }
    
    /**
     * Atualiza métricas de FPS
     */
    private fun updateFpsMetrics(frameTimeMs: Long) {
        synchronized(frameTimes) {
            frameTimes.add(frameTimeMs)
            if (frameTimes.size > maxFrameHistory) {
                frameTimes.removeAt(0)
            }
            
            // Calcular FPS médio
            if (frameTimes.size >= 5) {
                val avgFrameTime = frameTimes.average()
                val fps = if (avgFrameTime > 0) 1000.0 / avgFrameTime else 0.0
                
                scope.launch(Dispatchers.Main) {
                    onFpsCallback?.invoke(fps.toFloat())
                }
            }
        }
    }
    
    /**
     * Obtém FPS atual
     */
    fun getCurrentFps(): Float {
        synchronized(frameTimes) {
            if (frameTimes.isEmpty()) return 0f
            val avgFrameTime = frameTimes.average()
            return if (avgFrameTime > 0) (1000.0 / avgFrameTime).toFloat() else 0f
        }
    }
    
    /**
     * Obtém latência média em ms
     */
    fun getAverageLatency(): Long {
        synchronized(frameTimes) {
            return if (frameTimes.isEmpty()) 0L else frameTimes.average().toLong()
        }
    }
    
    /**
     * Verifica se está processando
     */
    fun isProcessing(): Boolean = isProcessing.get()
    
    /**
     * Cancela processamento atual
     */
    fun cancel() {
        currentJob?.cancel()
        isProcessing.set(false)
    }
    
    /**
     * Reseta métricas
     */
    fun resetMetrics() {
        synchronized(frameTimes) {
            frameTimes.clear()
        }
    }
    
    /**
     * Libera recursos
     */
    fun release() {
        cancel()
        onResultCallback = null
        onFpsCallback = null
        onErrorCallback = null
    }
}
