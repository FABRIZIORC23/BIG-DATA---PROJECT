package com.example.edumanager.utils

import android.app.AlarmManager
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.os.Build
import androidx.core.app.NotificationCompat
import com.example.edumanager.DashboardEstudianteActivity
import com.example.edumanager.R
import java.text.SimpleDateFormat
import java.util.*

object NotificationHelper {

    private const val CHANNEL_ID = "assignment_notifications"
    private const val CHANNEL_NAME = "Recordatorios de Tareas"
    
    fun createNotificationChannel(context: Context) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val channel = NotificationChannel(
                CHANNEL_ID,
                CHANNEL_NAME,
                NotificationManager.IMPORTANCE_HIGH
            ).apply {
                description = "Notificaciones para recordar tareas próximas a vencer"
                enableVibration(true)
            }
            
            val notificationManager = context.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
            notificationManager.createNotificationChannel(channel)
        }
    }

    fun scheduleAssignmentNotification(
        context: Context,
        assignmentId: String,
        title: String,
        dueDate: Date,
        dueTime: String
    ) {
        createNotificationChannel(context)
        
        // Parse time
        val timeParts = dueTime.split(":")
        val hour = timeParts.getOrNull(0)?.toIntOrNull() ?: 23
        val minute = timeParts.getOrNull(1)?.toIntOrNull() ?: 59
        
        // Set notification time to 24 hours before due date
        val calendar = Calendar.getInstance().apply {
            time = dueDate
            set(Calendar.HOUR_OF_DAY, hour)
            set(Calendar.MINUTE, minute)
            set(Calendar.SECOND, 0)
            add(Calendar.HOUR_OF_DAY, -24) // 24 hours before
        }
        
        val notificationTime = calendar.timeInMillis
        
        // Don't schedule if time has already passed
        if (notificationTime <= System.currentTimeMillis()) {
            return
        }
        
        val intent = Intent(context, AssignmentNotificationReceiver::class.java).apply {
            putExtra("assignment_id", assignmentId)
            putExtra("assignment_title", title)
        }
        
        val pendingIntent = PendingIntent.getBroadcast(
            context,
            assignmentId.hashCode(),
            intent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        
        val alarmManager = context.getSystemService(Context.ALARM_SERVICE) as AlarmManager
        alarmManager.setExactAndAllowWhileIdle(
            AlarmManager.RTC_WAKEUP,
            notificationTime,
            pendingIntent
        )
    }

    class AssignmentNotificationReceiver : BroadcastReceiver() {
        override fun onReceive(context: Context, intent: Intent) {
            val assignmentId = intent.getStringExtra("assignment_id") ?: return
            val title = intent.getStringExtra("assignment_title") ?: "Tarea"
            
            showNotification(context, assignmentId, title)
        }
        
        private fun showNotification(context: Context, assignmentId: String, title: String) {
            val notificationIntent = Intent(context, DashboardEstudianteActivity::class.java)
            val pendingIntent = PendingIntent.getActivity(
                context,
                0,
                notificationIntent,
                PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
            )
            
            val notification = NotificationCompat.Builder(context, CHANNEL_ID)
                .setSmallIcon(R.drawable.ic_notification)
                .setContentTitle("⏰ Tarea próxima a vencer")
                .setContentText("$title vence mañana")
                .setPriority(NotificationCompat.PRIORITY_HIGH)
                .setAutoCancel(true)
                .setContentIntent(pendingIntent)
                .build()
            
            val notificationManager = context.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
            notificationManager.notify(assignmentId.hashCode(), notification)
        }
    }
}
