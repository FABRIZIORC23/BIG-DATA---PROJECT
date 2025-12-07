package com.example.edumanager.models

data class Student(
    val uid: String = "",
    val name: String = "",
    val email: String = "",
    val carrera: String = "",
    val ciclo: String = "",
    val universidadNombre: String = "",
    val photoUrl: String? = null,
    val enrolledCourses: List<String> = emptyList()
)
