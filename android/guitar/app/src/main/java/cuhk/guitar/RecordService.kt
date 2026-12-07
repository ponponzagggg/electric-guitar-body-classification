package cuhk.guitar

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.MediaRecorder
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.util.Log
import android.os.Build
import android.os.Environment
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.ParcelFileDescriptor
import android.provider.MediaStore
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

object RecordStatus {
    @Volatile var running = false
    @Volatile var notice: String? = null
    var listener: (() -> Unit)? = null

    fun publish() {
        val callback = listener ?: return
        Handler(Looper.getMainLooper()).post(callback)
    }
}

class RecordService : Service() {
    private var projection: MediaProjection? = null
    private var display: VirtualDisplay? = null
    private var recorder: MediaRecorder? = null
    private var output: Uri? = null
    private var descriptor: ParcelFileDescriptor? = null
    private val finished = AtomicBoolean(false)
    private var appOnly = false
    private var encoderStarted = false

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            finish(keep = true)
            return START_NOT_STICKY
        }
        val code = intent?.getIntExtra(EXTRA_CODE, 0) ?: 0
        val data = intent?.parcelData()
        val width = intent?.getIntExtra(EXTRA_WIDTH, 0) ?: 0
        val height = intent?.getIntExtra(EXTRA_HEIGHT, 0) ?: 0
        val dpi = intent?.getIntExtra(EXTRA_DPI, 0) ?: 0
        if (data == null || width == 0 || height == 0) {
            stopSelf()
            return START_NOT_STICKY
        }
        startForeground(
            NOTIFICATION_ID,
            notification(),
            ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION,
        )
        try {
            begin(code, data, width, height, dpi)
            RecordStatus.running = true
            RecordStatus.publish()
        } catch (error: Throwable) {
            Log.e(TAG, "recording failed", error)
            RecordStatus.notice = "Could not start recording"
            finish(keep = false)
        }
        return START_NOT_STICKY
    }

    private fun begin(code: Int, data: Intent, width: Int, height: Int, dpi: Int) {
        val name = "guitar-" + SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date()) + ".mp4"
        val values = ContentValues().apply {
            put(MediaStore.Video.Media.DISPLAY_NAME, name)
            put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
            put(MediaStore.Video.Media.RELATIVE_PATH, Environment.DIRECTORY_MOVIES + "/Guitar")
            put(MediaStore.Video.Media.IS_PENDING, 1)
        }
        val uri = contentResolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values)
            ?: error("Could not create the video file")
        output = uri
        val opened = contentResolver.openFileDescriptor(uri, "w")
            ?: error("Could not open the video file")
        descriptor = opened
        val media = if (Build.VERSION.SDK_INT >= 31) MediaRecorder(this) else MediaRecorder()
        recorder = media
        media.setVideoSource(MediaRecorder.VideoSource.SURFACE)
        media.setOutputFormat(MediaRecorder.OutputFormat.MPEG_4)
        media.setVideoEncoder(MediaRecorder.VideoEncoder.H264)
        media.setVideoSize(width, height)
        media.setVideoFrameRate(30)
        media.setVideoEncodingBitRate(8_000_000)
        media.setOutputFile(opened.fileDescriptor)
        media.prepare()
        val manager = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        val capture = manager.getMediaProjection(code, data)
        projection = capture
        val handler = Handler(Looper.getMainLooper())
        capture.registerCallback(object : MediaProjection.Callback() {
            override fun onStop() {
                finish(keep = true)
            }

            override fun onCapturedContentResize(width: Int, height: Int) {
                if (!appOnly || width <= 0 || height <= 0) return
                try {
                    display?.resize(width - width % 2, height - height % 2, dpi)
                } catch (error: Throwable) {
                    Log.w(TAG, "resize failed", error)
                }
            }

            override fun onCapturedContentVisibilityChanged(isVisible: Boolean) {
                if (!encoderStarted) return
                val current = recorder ?: return
                try {
                    if (isVisible) current.resume() else current.pause()
                } catch (_: Throwable) {
                }
            }
        }, handler)
        val surface = media.surface
        val callback = object : VirtualDisplay.Callback() {}
        display = try {
            capture.createVirtualDisplay(
                "guitar",
                width,
                height,
                dpi,
                DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
                surface,
                callback,
                handler,
            )
        } catch (mirrored: Throwable) {
            Log.w(TAG, "full-screen mirror rejected, recording this app only", mirrored)
            appOnly = true
            capture.createVirtualDisplay("guitar", width, height, dpi, 0, surface, callback, handler)
        }
        try {
            media.start()
        } catch (started: Throwable) {
            if (appOnly) throw started
            Log.w(TAG, "mirror start failed, recording this app only", started)
            display?.release()
            appOnly = true
            display = capture.createVirtualDisplay("guitar", width, height, dpi, 0, surface, callback, handler)
            media.start()
        }
        encoderStarted = true
    }

    private fun finish(keep: Boolean) {
        if (!finished.compareAndSet(false, true)) return
        val media = recorder
        recorder = null
        try {
            media?.stop()
        } catch (_: Throwable) {
        }
        try {
            display?.release()
        } catch (_: Throwable) {
        }
        display = null
        try {
            projection?.stop()
        } catch (_: Throwable) {
        }
        projection = null
        try {
            media?.release()
        } catch (_: Throwable) {
        }
        try {
            descriptor?.close()
        } catch (_: Throwable) {
        }
        descriptor = null
        val uri = output
        output = null
        if (uri != null) {
            if (keep) {
                val done = ContentValues().apply { put(MediaStore.Video.Media.IS_PENDING, 0) }
                contentResolver.update(uri, done, null, null)
                RecordStatus.notice = "Saved to Movies/Guitar"
            } else {
                contentResolver.delete(uri, null, null)
            }
        }
        RecordStatus.running = false
        RecordStatus.publish()
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    private fun notification(): Notification {
        val manager = getSystemService(NotificationManager::class.java)
        val channel = NotificationChannel(CHANNEL, "Screen recording", NotificationManager.IMPORTANCE_LOW)
        manager.createNotificationChannel(channel)
        return Notification.Builder(this, CHANNEL)
            .setContentTitle("Recording the demo")
            .setSmallIcon(android.R.drawable.presence_video_online)
            .setOngoing(true)
            .build()
    }

    companion object {
        const val ACTION_STOP = "cuhk.guitar.STOP_RECORD"
        const val EXTRA_CODE = "code"
        const val EXTRA_DATA = "data"
        const val EXTRA_WIDTH = "width"
        const val EXTRA_HEIGHT = "height"
        const val EXTRA_DPI = "dpi"
        private const val CHANNEL = "record"
        private const val NOTIFICATION_ID = 7
        private const val TAG = "GuitarRecord"
    }
}

private fun Intent.parcelData(): Intent? {
    return if (Build.VERSION.SDK_INT >= 33) {
        getParcelableExtra(RecordService.EXTRA_DATA, Intent::class.java)
    } else {
        @Suppress("DEPRECATION")
        getParcelableExtra(RecordService.EXTRA_DATA)
    }
}
