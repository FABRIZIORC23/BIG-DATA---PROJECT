package com.example.edumanager.models

import com.google.firebase.Timestamp

data class Schedule(
    val id: String = "",
    val professorId: String = "",
    val courseId: String = "",
    val courseName: String = "",
    val dayOfWeek: String = "", // Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday
    val startTime: String = "", // HH:mm format
    val endTime: String = "",
    val classroom: String = "",
    val color: String = "#1976D2", // Default blue
    val createdAt: Timestamp? = null
) {
    companion object {
        val DAYS_OF_WEEK = listOf(
            "Lunes",
            "Martes",
            "Miércoles",
            "Jueves",
            "Viernes",
            "Sábado",
            "Domingo"
        )
        
        val COURSE_COLORS = listOf(
            "#1976D2", // Blue
            "#43A047", // Green
            "#E53935", // Red
            "#FBC02D", // Yellow
            "#8E24AA", // Purple
            "#00ACC1", // Cyan
            "#FB8C00", // Orange
            "#5E35B1"  // Deep Purple
        )
    }
}
