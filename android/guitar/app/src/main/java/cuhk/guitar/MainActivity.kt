package cuhk.guitar

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.media.projection.MediaProjectionManager
import android.os.Bundle
import android.util.Log
import android.util.Size
import android.view.View
import android.view.WindowManager
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import cuhk.guitar.databinding.ActivityMainBinding
import java.io.File
import java.util.concurrent.Executors
import kotlin.math.roundToInt

class MainActivity : AppCompatActivity() {
    private lateinit var binding: ActivityMainBinding
    private val cameraExecutor = Executors.newSingleThreadExecutor()
    private var classifier: Classifier? = null
    private var preprocessor: Preprocessor? = null
    private var announced: String? = null
    private var ignoreSelection = true
    private val requestCamera = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) startCamera() else binding.label.text = "Allow the camera to use this demo"
    }
    private val requestCapture = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
        val data = result.data
        if (result.resultCode != RESULT_OK || data == null) {
            refreshRecordButton()
            return@registerForActivityResult
        }
        val metrics = windowManager.currentWindowMetrics.bounds
        var width = metrics.width()
        var height = metrics.height()
        if (width % 2 != 0) width -= 1
        if (height % 2 != 0) height -= 1
        val intent = Intent(this, RecordService::class.java)
            .putExtra(RecordService.EXTRA_CODE, result.resultCode)
            .putExtra(RecordService.EXTRA_DATA, data)
            .putExtra(RecordService.EXTRA_WIDTH, width)
            .putExtra(RecordService.EXTRA_HEIGHT, height)
            .putExtra(RecordService.EXTRA_DPI, resources.configuration.densityDpi)
        ContextCompat.startForegroundService(this, intent)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        if (intent.getBooleanExtra("bench", false)) {
            binding.label.textSize = 16f
            binding.label.text = "Measuring preprocess"
            cameraExecutor.execute {
                val report = try {
                    Preprocessor.benchmark()
                } catch (error: Throwable) {
                    Log.e(TAG, "preprocess bench failed", error)
                    error.stackTraceToString()
                }
                File(filesDir, "preprocess.txt").writeText(report)
                Log.i(TAG, report)
                runOnUiThread { binding.label.text = report }
            }
            return
        }
        val names = Catalog.models.map { it.name }
        binding.model.adapter = ArrayAdapter(this, R.layout.model_item, names)
        binding.model.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                if (ignoreSelection) {
                    ignoreSelection = false
                    return
                }
                applyModel(position)
            }

            override fun onNothingSelected(parent: AdapterView<*>?) = Unit
        }
        binding.model.setSelection(Catalog.DEFAULT)
        binding.record.setOnClickListener {
            if (RecordStatus.running) {
                startService(Intent(this, RecordService::class.java).setAction(RecordService.ACTION_STOP))
            } else {
                val manager = getSystemService(MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
                requestCapture.launch(manager.createScreenCaptureIntent())
            }
        }
        applyModel(Catalog.DEFAULT)
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            requestCamera.launch(Manifest.permission.CAMERA)
        }
    }

    override fun onStart() {
        super.onStart()
        RecordStatus.listener = { refreshRecordButton() }
        refreshRecordButton()
    }

    override fun onStop() {
        RecordStatus.listener = null
        super.onStop()
    }

    private fun applyModel(index: Int) {
        val spec = Catalog.models[index]
        binding.label.text = "Loading ${spec.name}"
        cameraExecutor.execute {
            val opened = try {
                Classifier.open(this, spec)
            } catch (error: Throwable) {
                Log.e(TAG, "model failed ${spec.name}", error)
                null
            }
            if (opened == null) {
                runOnUiThread {
                    binding.label.text = "${spec.name} did not start"
                    binding.model.setSelection(classifier?.spec?.let { current ->
                        Catalog.models.indexOfFirst { it.name == current.name }
                    } ?: Catalog.DEFAULT)
                }
                return@execute
            }
            val previous = classifier
            classifier = opened
            preprocessor = Preprocessor(spec)
            previous?.close()
            runOnUiThread { binding.label.text = spec.name }
        }
    }

    private fun refreshRecordButton() {
        binding.record.text = if (RecordStatus.running) "Stop" else "Record"
        val notice = RecordStatus.notice
        if (notice != null && notice != announced) {
            announced = notice
            Toast.makeText(this, notice, Toast.LENGTH_LONG).show()
        }
    }

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            val provider = future.get()
            val strategy = ResolutionStrategy(Size(1280, 720), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER)
            val selector = ResolutionSelector.Builder().setResolutionStrategy(strategy).build()
            val preview = Preview.Builder().setResolutionSelector(selector).build()
            preview.setSurfaceProvider(binding.preview.surfaceProvider)
            val analysis = ImageAnalysis.Builder()
                .setResolutionSelector(selector)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
                .build()
            analysis.setAnalyzer(cameraExecutor) { image ->
                try {
                    val current = classifier
                    val prepare = preprocessor
                    if (current == null || prepare == null) return@setAnalyzer
                    val frame = Preprocessor.frameOf(image)
                    val started = System.nanoTime()
                    val input = prepare.encode(frame)
                    val prepared = System.nanoTime()
                    val result = current.run(input)
                    val finished = System.nanoTime()
                    val prepMs = (prepared - started) / 1_000_000
                    val modelMs = (finished - prepared) / 1_000_000
                    val percent = (result.probability * 100).roundToInt()
                    val known = result.shown != "Unknown"
                    runOnUiThread {
                        binding.label.text = result.shown
                        binding.label.setTextColor(if (known) 0xFFFFFFFF.toInt() else 0xFFC8C8D4.toInt())
                        binding.detail.visibility = View.GONE
                        binding.confidence.visibility = View.VISIBLE
                        binding.confidence.progress = percent
                        binding.confidence.progressTintList = android.content.res.ColorStateList.valueOf(
                            if (known) 0xFFF2C14E.toInt() else 0xFF9A9AAA.toInt(),
                        )
                        binding.meta.text = "$percent%   ·   prep ${prepMs} ms   ·   model ${modelMs} ms"
                    }
                } catch (error: Throwable) {
                    Log.e(TAG, "frame failed", error)
                } finally {
                    image.close()
                }
            }
            provider.unbindAll()
            provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
        }, ContextCompat.getMainExecutor(this))
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
        classifier?.close()
    }

    companion object {
        private const val TAG = "GuitarBench"
    }
}
