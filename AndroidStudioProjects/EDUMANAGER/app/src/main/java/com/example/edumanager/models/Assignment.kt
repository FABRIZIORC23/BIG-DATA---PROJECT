package com.example.edumanager.models

import com.google.firebase.Timestamp

data class Assignment(
    val id: String = "",
    val title: String = "",
    val description: String = "",
    val courseId: String = "",
    val courseName: String = "",
    val studentId: String = "",
    val dueDate: Timestamp? = null,
    val dueTime: String = "", // HH:mm format
    val priority: String = "medium", // low, medium, high
    val maxScore: Double = 100.0,
    val submitted: Boolean = false,
    val submissionUrl: String? = null,
    val grade: Double? = null,
    val notificationScheduled: Boolean = false
)
