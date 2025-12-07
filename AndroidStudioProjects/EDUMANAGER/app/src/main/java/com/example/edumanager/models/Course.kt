package com.example.edumanager.models

data class Course(
    val id: String = "",
    val name: String = "",
    val description: String = "",
    val professorId: String = "",
    val studentId: String = "", // Student who created/enrolled
    val imageUrl: String? = null // Course image URL
)
