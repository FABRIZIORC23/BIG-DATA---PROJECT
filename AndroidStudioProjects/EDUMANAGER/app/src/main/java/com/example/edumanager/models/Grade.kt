package com.example.edumanager.models

data class Grade(
    val id: String = "",
    val courseId: String = "",
    val courseName: String = "",
    val assignmentName: String = "",
    val score: Double = 0.0,
    val maxScore: Double = 100.0,
    val feedback: String = ""
) {
    fun calculatePercentage(): Double = if (maxScore > 0) (score / maxScore) * 100 else 0.0
    
    fun calculateLetterGrade(): String {
        val pct = calculatePercentage()
        return when {
            pct >= 90 -> "A"
            pct >= 80 -> "B"
            pct >= 70 -> "C"
            pct >= 60 -> "D"
            else -> "F"
        }
    }
}
