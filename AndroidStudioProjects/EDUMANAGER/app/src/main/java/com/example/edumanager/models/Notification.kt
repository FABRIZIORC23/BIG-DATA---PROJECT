package com.example.edumanager.models

import com.google.firebase.Timestamp

data class Notification(
    val id: String = "",
    val title: String = "",
    val message: String = "",
    val type: String = "info", // info, warning, success, assignment
    val timestamp: Timestamp? = null,
    val read: Boolean = false,
    val actionUrl: String? = null
)
