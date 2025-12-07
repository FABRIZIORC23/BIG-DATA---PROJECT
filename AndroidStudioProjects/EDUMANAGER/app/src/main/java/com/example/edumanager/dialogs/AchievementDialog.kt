package com.example.edumanager.dialogs

import android.app.Dialog
import android.content.Context
import android.graphics.Color
import android.graphics.drawable.ColorDrawable
import android.view.LayoutInflater
import android.view.Window
import android.view.animation.AnimationUtils
import android.widget.ImageView
import android.widget.TextView
import com.example.edumanager.R
import com.example.edumanager.models.Achievement

object AchievementDialog {

    fun show(context: Context, achievement: Achievement) {
        val dialog = Dialog(context)
        dialog.requestWindowFeature(Window.FEATURE_NO_TITLE)
        dialog.window?.setBackgroundDrawable(ColorDrawable(Color.TRANSPARENT))
        
        val view = LayoutInflater.from(context).inflate(R.layout.dialog_achievement, null)
        dialog.setContentView(view)

        val icon = view.findViewById<ImageView>(R.id.ivAchievementIcon)
        val name = view.findViewById<TextView>(R.id.tvAchievementName)
        val description = view.findViewById<TextView>(R.id.tvAchievementDescription)
        val points = view.findViewById<TextView>(R.id.tvAchievementPoints)

        // Set achievement data
        name.text = achievement.name
        description.text = achievement.description
        points.text = "+${achievement.pointsRequired} puntos"

        // Set icon based on achievement type
        val iconRes = when (achievement.iconName) {
            "trophy" -> R.drawable.ic_trophy
            "star" -> R.drawable.ic_star
            "medal" -> R.drawable.ic_medal
            else -> R.drawable.ic_trophy
        }
        icon.setImageResource(iconRes)

        // Animate icon
        val scaleAnimation = AnimationUtils.loadAnimation(context, R.anim.scale_bounce)
        icon.startAnimation(scaleAnimation)

        dialog.show()

        // Auto-dismiss after 3 seconds
        view.postDelayed({
            if (dialog.isShowing) {
                dialog.dismiss()
            }
        }, 3000)
    }
}
