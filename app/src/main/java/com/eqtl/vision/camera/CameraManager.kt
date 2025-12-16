package com.eqtl.vision.camera

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.util.Log
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.exifinterface.media.ExifInterface
import androidx.lifecycle.LifecycleOwner
import java.io.File
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * Gerenciador de câmera usando CameraX
 * Modo: Preview + Captura de foto (sem inferência em tempo real)
 */
class CameraManager(
    private val context: Context,
    private val lifecycleOwner: LifecycleOwner,
    private val previewView: PreviewView
) {
    
    companion object {
        private const val TAG = "CameraManager"
    }
    
    // Estado
    private var camera: Camera? = null
    private var cameraProvider: ProcessCameraProvider? = null
    private var imageCapture: ImageCapture? = null
    
    // Executor para captura
    private val captureExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    
    // Arquivo temporário para captura
    private var tempFile: File? = null
    
    /**
     * Inicia a câmera (apenas preview, sem análise)
     */
    fun startCamera(
        onStarted: () -> Unit = {},
        onError: (Exception) -> Unit = {}
    ) {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(context)
        
        cameraProviderFuture.addListener({
            try {
                cameraProvider = cameraProviderFuture.get()
                bindCameraUseCases()
                onStarted()
            } catch (e: Exception) {
                Log.e(TAG, "Failed to start camera", e)
                onError(e)
            }
        }, ContextCompat.getMainExecutor(context))
    }
    
    /**
     * Configura e vincula os use cases da câmera
     */
    private fun bindCameraUseCases() {
        val cameraProvider = cameraProvider ?: run {
            Log.e(TAG, "Camera provider is null")
            return
        }
        
        // Desvincular use cases anteriores
        cameraProvider.unbindAll()
        
        // Configurar preview
        val preview = Preview.Builder()
            .build()
            .also {
                it.setSurfaceProvider(previewView.surfaceProvider)
            }
        
        // Configurar captura de imagem - salva em arquivo (mais confiável)
        imageCapture = ImageCapture.Builder()
            .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
            .setTargetRotation(previewView.display?.rotation ?: android.view.Surface.ROTATION_0)
            .build()
        
        // Selecionar câmera traseira
        val cameraSelector = CameraSelector.Builder()
            .requireLensFacing(CameraSelector.LENS_FACING_BACK)
            .build()
        
        try {
            // Vincular apenas preview + captura
            camera = cameraProvider.bindToLifecycle(
                lifecycleOwner,
                cameraSelector,
                preview,
                imageCapture
            )
            
            Log.i(TAG, "Camera bound successfully (preview + capture mode)")
            
        } catch (e: Exception) {
            Log.e(TAG, "Failed to bind camera use cases", e)
        }
    }
    
    /**
     * Captura uma foto e retorna como Bitmap
     * Usa arquivo temporário para máxima compatibilidade
     */
    fun capturePhoto(
        onCaptured: (Bitmap) -> Unit,
        onError: (Exception) -> Unit
    ) {
        val capture = imageCapture ?: run {
            Log.e(TAG, "ImageCapture not initialized")
            onError(IllegalStateException("ImageCapture not initialized"))
            return
        }
        
        // Criar arquivo temporário
        tempFile = File.createTempFile("capture_", ".jpg", context.cacheDir)
        val outputOptions = ImageCapture.OutputFileOptions.Builder(tempFile!!).build()
        
        Log.d(TAG, "Starting photo capture to: ${tempFile?.absolutePath}")
        
        capture.takePicture(
            outputOptions,
            captureExecutor,
            object : ImageCapture.OnImageSavedCallback {
                override fun onImageSaved(outputFileResults: ImageCapture.OutputFileResults) {
                    try {
                        Log.d(TAG, "Image saved successfully")
                        
                        val bitmap = loadBitmapFromFile(tempFile!!)
                        
                        // Deletar arquivo temporário
                        tempFile?.delete()
                        tempFile = null
                        
                        if (bitmap != null) {
                            Log.d(TAG, "Bitmap loaded: ${bitmap.width}x${bitmap.height}")
                            ContextCompat.getMainExecutor(context).execute {
                                onCaptured(bitmap)
                            }
                        } else {
                            Log.e(TAG, "Failed to load bitmap from file")
                            ContextCompat.getMainExecutor(context).execute {
                                onError(Exception("Failed to load bitmap from file"))
                            }
                        }
                    } catch (e: Exception) {
                        Log.e(TAG, "Error processing saved image", e)
                        tempFile?.delete()
                        tempFile = null
                        ContextCompat.getMainExecutor(context).execute {
                            onError(e)
                        }
                    }
                }
                
                override fun onError(exception: ImageCaptureException) {
                    Log.e(TAG, "Photo capture failed: ${exception.imageCaptureError}", exception)
                    tempFile?.delete()
                    tempFile = null
                    ContextCompat.getMainExecutor(context).execute {
                        onError(exception)
                    }
                }
            }
        )
    }
    
    /**
     * Carrega bitmap do arquivo com rotação correta
     */
    private fun loadBitmapFromFile(file: File): Bitmap? {
        return try {
            // Decodificar bitmap
            val options = BitmapFactory.Options().apply {
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }
            val bitmap = BitmapFactory.decodeFile(file.absolutePath, options)
            
            if (bitmap == null) {
                Log.e(TAG, "Failed to decode bitmap from file")
                return null
            }
            
            // Ler orientação EXIF
            val exif = ExifInterface(file.absolutePath)
            val orientation = exif.getAttributeInt(
                ExifInterface.TAG_ORIENTATION,
                ExifInterface.ORIENTATION_NORMAL
            )
            
            // Rotacionar se necessário
            val rotation = when (orientation) {
                ExifInterface.ORIENTATION_ROTATE_90 -> 90f
                ExifInterface.ORIENTATION_ROTATE_180 -> 180f
                ExifInterface.ORIENTATION_ROTATE_270 -> 270f
                else -> 0f
            }
            
            if (rotation != 0f) {
                val matrix = Matrix().apply { postRotate(rotation) }
                val rotated = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
                if (rotated != bitmap) {
                    bitmap.recycle()
                }
                rotated
            } else {
                bitmap
            }
        } catch (e: Exception) {
            Log.e(TAG, "Error loading bitmap from file", e)
            null
        }
    }
    
    /**
     * Habilita/desabilita a lanterna
     */
    fun setTorchEnabled(enabled: Boolean) {
        camera?.cameraControl?.enableTorch(enabled)
    }
    
    /**
     * Verifica se a lanterna está disponível
     */
    fun isTorchAvailable(): Boolean {
        return camera?.cameraInfo?.hasFlashUnit() == true
    }
    
    /**
     * Obtém o estado atual da lanterna
     */
    fun isTorchEnabled(): Boolean {
        return camera?.cameraInfo?.torchState?.value == 1
    }
    
    /**
     * Define o nível de zoom
     */
    fun setZoomRatio(ratio: Float) {
        camera?.cameraControl?.setZoomRatio(ratio)
    }
    
    /**
     * Obtém o zoom atual
     */
    fun getZoomRatio(): Float {
        return camera?.cameraInfo?.zoomState?.value?.zoomRatio ?: 1f
    }
    
    /**
     * Obtém o range de zoom disponível
     */
    fun getZoomRange(): ClosedFloatingPointRange<Float> {
        val zoomState = camera?.cameraInfo?.zoomState?.value
        return (zoomState?.minZoomRatio ?: 1f)..(zoomState?.maxZoomRatio ?: 1f)
    }
    
    /**
     * Foca em um ponto específico da tela
     */
    fun focusOnPoint(x: Float, y: Float) {
        try {
            val factory = previewView.meteringPointFactory
            val point = factory.createPoint(x, y)
            val action = androidx.camera.core.FocusMeteringAction.Builder(point).build()
            camera?.cameraControl?.startFocusAndMetering(action)
        } catch (e: Exception) {
            Log.e(TAG, "Error focusing on point", e)
        }
    }
    
    /**
     * Para a câmera
     */
    fun stopCamera() {
        try {
            cameraProvider?.unbindAll()
            camera = null
            Log.i(TAG, "Camera stopped")
        } catch (e: Exception) {
            Log.e(TAG, "Error stopping camera", e)
        }
    }
    
    /**
     * Libera recursos
     */
    fun release() {
        stopCamera()
        captureExecutor.shutdown()
        tempFile?.delete()
        tempFile = null
    }
}
