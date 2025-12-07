package com.example.edumanager.utils

import android.content.Context
import android.media.MediaPlayer

object MediaHelper {

    private var mediaPlayer: MediaPlayer? = null

    fun playSound(context: Context, resId: Int) {
        stopSound()
        mediaPlayer = MediaPlayer.create(context, resId)
        mediaPlayer?.start()
        mediaPlayer?.setOnCompletionListener {
            it.release()
            mediaPlayer = null
        }
    }

    fun stopSound() {
        mediaPlayer?.stop()
        mediaPlayer?.release()
        mediaPlayer = null
    }
}
