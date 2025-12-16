package com.eqtl.vision.ui

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.os.Bundle
import android.os.VibrationEffect
import android.os.Vibrator
import android.util.Log
import android.view.View
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import androidx.lifecycle.lifecycleScope
import com.eqtl.vision.R
import com.eqtl.vision.camera.CameraManager
import com.eqtl.vision.databinding.ActivityMainBinding
import com.eqtl.vision.inference.TFLiteInferenceService
import com.eqtl.vision.model.InferenceResult
import com.eqtl.vision.model.ReadingGrade
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Activity principal do EQTL Vision
 * Fluxo: Preview → Captura → Inferência → Resultado/Retry
 */
class MainActivity : AppCompatActivity() {
    
    companion object {
        private const val TAG = "MainActivity"
        private const val MIN_CONFIDENCE_THRESHOLD = 0.75f
    }
    
    private lateinit var binding: ActivityMainBinding
    private var inferenceService: TFLiteInferenceService? = null
    private var cameraManager: CameraManager? = null
    
    private var lastCapturedBitmap: Bitmap? = null
    private var lastResult: InferenceResult? = null
    private var isFlashOn = false
    private var isCapturing = false
    
    private val cameraPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { isGranted ->
        if (isGranted) {
            initializeServices()
        } else {
            showPermissionDeniedMessage()
        }
    }
    
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        
        setupFullScreen()
        
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)
        
        setupUI()
        checkCameraPermission()
    }
    
    private fun setupFullScreen() {
        try {
            WindowCompat.setDecorFitsSystemWindows(window, false)
            WindowInsetsControllerCompat(window, window.decorView).let { controller ->
                controller.hide(WindowInsetsCompat.Type.systemBars())
                controller.systemBarsBehavior = 
                    WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
            }
        } catch (e: Exception) {
            Log.e(TAG, "Error setting up fullscreen", e)
        }
    }
    
    private fun setupUI() {
        binding.captureButton.setOnClickListener {
            if (!isCapturing) {
                capturePhoto()
            }
        }
        
        binding.flashButton.setOnClickListener {
            toggleFlash()
        }
        
        binding.retryButton.setOnClickListener {
            hideResultOverlay()
        }
        
        binding.confirmButton.setOnClickListener {
            confirmReading()
        }
        
        binding.cameraPreview.setOnTouchListener { _, event ->
            cameraManager?.focusOnPoint(event.x, event.y)
            true
        }
        
        updateUIState(isLoading = true)
    }
    
    private fun checkCameraPermission() {
        when {
            ContextCompat.checkSelfPermission(
                this,
                Manifest.permission.CAMERA
            ) == PackageManager.PERMISSION_GRANTED -> {
                initializeServices()
            }
            shouldShowRequestPermissionRationale(Manifest.permission.CAMERA) -> {
                showPermissionRationale()
            }
            else -> {
                cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
            }
        }
    }
    
    private fun initializeServices() {
        lifecycleScope.launch {
            try {
                binding.loadingSubtext.text = "Inicializando..."
                
                // Inicializar serviço de inferência
                val service = TFLiteInferenceService(this@MainActivity)
                inferenceService = service
                
                val success = service.initializeModels { message, _ ->
                    runOnUiThread {
                        binding.loadingSubtext.text = message
                    }
                }
                
                if (!success) {
                    withContext(Dispatchers.Main) {
                        showError("Erro ao carregar modelos")
                    }
                    return@launch
                }
                
                // Inicializar câmera
                withContext(Dispatchers.Main) {
                    setupCamera()
                    updateUIState(isLoading = false)
                }
                
            } catch (e: Exception) {
                Log.e(TAG, "Failed to initialize services", e)
                withContext(Dispatchers.Main) {
                    showError("Erro: ${e.message}")
                }
            }
        }
    }
    
    private fun setupCamera() {
        try {
            val manager = CameraManager(
                context = this,
                lifecycleOwner = this,
                previewView = binding.cameraPreview
            )
            cameraManager = manager
            
            manager.startCamera(
                onStarted = {
                    Log.i(TAG, "Camera started")
                },
                onError = { e ->
                    Log.e(TAG, "Camera error", e)
                    showError("Erro na câmera: ${e.message}")
                }
            )
        } catch (e: Exception) {
            Log.e(TAG, "Error setting up camera", e)
            showError("Erro ao iniciar câmera")
        }
    }
    
    private fun capturePhoto() {
        val manager = cameraManager
        if (manager == null) {
            showError("Câmera não inicializada")
            return
        }
        
        isCapturing = true
        showProcessingOverlay()
        vibrateShort()
        
        manager.capturePhoto(
            onCaptured = { bitmap ->
                Log.d(TAG, "Photo captured: ${bitmap.width}x${bitmap.height}")
                lastCapturedBitmap = bitmap
                processPhoto(bitmap)
            },
            onError = { e ->
                Log.e(TAG, "Capture error", e)
                isCapturing = false
                hideProcessingOverlay()
                showError("Erro ao capturar: ${e.message}")
            }
        )
    }
    
    private fun processPhoto(bitmap: Bitmap) {
        val service = inferenceService
        if (service == null) {
            isCapturing = false
            hideProcessingOverlay()
            showError("Serviço de inferência não inicializado")
            return
        }
        
        lifecycleScope.launch {
            try {
                binding.processingText.text = "Analisando imagem..."
                
                val result = withContext(Dispatchers.Default) {
                    service.runInference(bitmap)
                }
                
                lastResult = result
                
                withContext(Dispatchers.Main) {
                    isCapturing = false
                    hideProcessingOverlay()
                    showResultOverlay(bitmap, result)
                }
                
            } catch (e: Exception) {
                Log.e(TAG, "Inference error", e)
                withContext(Dispatchers.Main) {
                    isCapturing = false
                    hideProcessingOverlay()
                    showError("Erro na análise: ${e.message}")
                }
            }
        }
    }
    
    private fun showResultOverlay(bitmap: Bitmap, result: InferenceResult) {
        try {
            // Usar bitmap de debug com bounding boxes
            val displayBitmap = inferenceService?.lastDebugBitmap ?: bitmap
            binding.capturedImagePreview.setImageBitmap(displayBitmap)
            
            val isGoodQuality = result.confidence >= MIN_CONFIDENCE_THRESHOLD
            
            if (isGoodQuality) {
                binding.resultTitle.text = "✓ Leitura Capturada!"
                binding.resultTitle.setTextColor(getColor(R.color.success))
                binding.resultStatusIcon.setImageResource(android.R.drawable.ic_dialog_info)
                binding.resultStatusIcon.imageTintList = 
                    android.content.res.ColorStateList.valueOf(getColor(R.color.success))
                binding.tipsContainer.visibility = View.GONE
            } else {
                binding.resultTitle.text = "⚠ Qualidade Baixa"
                binding.resultTitle.setTextColor(getColor(R.color.warning))
                binding.resultStatusIcon.setImageResource(android.R.drawable.ic_dialog_alert)
                binding.resultStatusIcon.imageTintList = 
                    android.content.res.ColorStateList.valueOf(getColor(R.color.warning))
                binding.tipsContainer.visibility = View.VISIBLE
                binding.tipsList.text = generateTips(result)
            }
            
            // Mostrar leitura com canal se houver
            // Mostrar leitura com canal se houver
            val displayReading = if (result.reading.isNotEmpty()) {
                if (result.hasChannel && result.channelReading.isNotEmpty()) {
                    // Formato: [03] 06000
                    "[${result.channelReading}] ${result.reading}"
                } else {
                    result.reading
                }
            } else {
                "---"
            }
            binding.resultReading.text = displayReading
            
            val readingColor = when (result.grade) {
                ReadingGrade.A -> getColor(R.color.grade_a)
                ReadingGrade.B -> getColor(R.color.grade_b)
                ReadingGrade.C -> getColor(R.color.grade_c)
            }
            binding.resultReading.setTextColor(readingColor)
            
            val confidencePercent = (result.confidence * 100).toInt()
            binding.resultConfidenceLabel.text = "Confiança: $confidencePercent%"
            binding.resultConfidenceBar.progress = confidencePercent
            
            val confColor = when {
                confidencePercent >= 85 -> getColor(R.color.success)
                confidencePercent >= 70 -> getColor(R.color.warning)
                else -> getColor(R.color.error)
            }
            binding.resultConfidenceBar.progressTintList = 
                android.content.res.ColorStateList.valueOf(confColor)
            
            binding.resultOverlay.visibility = View.VISIBLE
            
        } catch (e: Exception) {
            Log.e(TAG, "Error showing result overlay", e)
        }
    }
    
    private fun generateTips(result: InferenceResult): String {
        val tips = mutableListOf<String>()
        
        if (result.digitDetections < 4) {
            tips.add("• Aproxime mais a câmera do medidor")
        }
        
        if (result.confidence < 0.5f) {
            tips.add("• Melhore a iluminação do ambiente")
            tips.add("• Certifique-se que o display está limpo")
        }
        
        if (result.reading.isEmpty()) {
            tips.add("• Posicione o medidor dentro da área guia")
        }
        
        tips.add("• Mantenha o celular estável ao capturar")
        tips.add("• Evite reflexos na tela do medidor")
        
        return tips.take(4).joinToString("\n")
    }
    
    private fun hideResultOverlay() {
        binding.resultOverlay.visibility = View.GONE
        
        lastCapturedBitmap?.let {
            if (!it.isRecycled) {
                it.recycle()
            }
        }
        lastCapturedBitmap = null
    }
    
    private fun confirmReading() {
        val result = lastResult
        
        val message = if (result != null && result.reading.isNotEmpty()) {
            "Leitura confirmada: ${result.reading}"
        } else {
            "Nenhuma leitura detectada"
        }
        
        Toast.makeText(this, message, Toast.LENGTH_LONG).show()
        Log.i(TAG, "Reading confirmed: ${result?.reading}, confidence: ${result?.confidence}")
        
        hideResultOverlay()
    }
    
    private fun toggleFlash() {
        val manager = cameraManager ?: return
        
        if (!manager.isTorchAvailable()) {
            Toast.makeText(this, "Flash não disponível", Toast.LENGTH_SHORT).show()
            return
        }
        
        isFlashOn = !isFlashOn
        manager.setTorchEnabled(isFlashOn)
        binding.flashButton.alpha = if (isFlashOn) 1f else 0.5f
    }
    
    private fun showProcessingOverlay() {
        binding.processingOverlay.visibility = View.VISIBLE
        binding.captureButton.isEnabled = false
    }
    
    private fun hideProcessingOverlay() {
        binding.processingOverlay.visibility = View.GONE
        binding.captureButton.isEnabled = true
    }
    
    private fun updateUIState(isLoading: Boolean) {
        binding.loadingOverlay.visibility = if (isLoading) View.VISIBLE else View.GONE
        binding.bottomPanel.visibility = if (isLoading) View.INVISIBLE else View.VISIBLE
        binding.flashButton.visibility = if (isLoading) View.INVISIBLE else View.VISIBLE
        binding.guideFrame.visibility = if (isLoading) View.INVISIBLE else View.VISIBLE
        binding.instructionText.visibility = if (isLoading) View.INVISIBLE else View.VISIBLE
    }
    
    private fun vibrateShort() {
        try {
            val vibrator = getSystemService(VIBRATOR_SERVICE) as? Vibrator
            if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.O) {
                vibrator?.vibrate(VibrationEffect.createOneShot(50, VibrationEffect.DEFAULT_AMPLITUDE))
            } else {
                @Suppress("DEPRECATION")
                vibrator?.vibrate(50)
            }
        } catch (e: Exception) {
            Log.e(TAG, "Vibration error", e)
        }
    }
    
    private fun showError(message: String) {
        Toast.makeText(this, message, Toast.LENGTH_LONG).show()
        Log.e(TAG, "Error: $message")
    }
    
    private fun showPermissionRationale() {
        AlertDialog.Builder(this)
            .setTitle("Permissão necessária")
            .setMessage("O aplicativo precisa de acesso à câmera para ler medidores de energia.")
            .setPositiveButton("Conceder") { _, _ ->
                cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
            }
            .setNegativeButton("Cancelar") { dialog, _ ->
                dialog.dismiss()
                showPermissionDeniedMessage()
            }
            .show()
    }
    
    private fun showPermissionDeniedMessage() {
        Toast.makeText(
            this,
            "Permissão de câmera negada",
            Toast.LENGTH_LONG
        ).show()
    }
    
    override fun onDestroy() {
        super.onDestroy()
        
        cameraManager?.release()
        cameraManager = null
        
        inferenceService?.release()
        inferenceService = null
        
        lastCapturedBitmap?.let {
            if (!it.isRecycled) {
                it.recycle()
            }
        }
        lastCapturedBitmap = null
    }
}
