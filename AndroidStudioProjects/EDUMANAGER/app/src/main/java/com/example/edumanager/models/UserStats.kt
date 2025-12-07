package com.example.edumanager.models

data class UserStats(
    val userId: String = "",
    val totalPoints: Int = 0,
    val level: Int = 1,
    val coursesCreated: Int = 0,
    val assignmentsCreated: Int = 0,
    val assignmentsCompleted: Int = 0,
    val assignmentsOnTime: Int = 0,
    val currentStreak: Int = 0,
    val longestStreak: Int = 0,
    val lastLoginDate: String = "", // yyyy-MM-dd format
    val unlockedAchievements: List<String> = emptyList()
) {
    fun calculateLevel(): Int {
        return when {
            totalPoints < 100 -> 1
            totalPoints < 300 -> 2
            totalPoints < 600 -> 3
            totalPoints < 1000 -> 4
            totalPoints < 1500 -> 5
            else -> 5 + ((totalPoints - 1500) / 500)
        }
    }
    
    fun getPointsToNextLevel(): Int {
        val nextLevelThreshold = when (level) {
            1 -> 100
            2 -> 300
            3 -> 600
            4 -> 1000
            5 -> 1500
            else -> 1500 + ((level - 5) * 500)
        }
        return nextLevelThreshold - totalPoints
    }
    
    fun getProgressToNextLevel(): Float {
        val currentLevelThreshold = when (level) {
            1 -> 0
            2 -> 100
            3 -> 300
            4 -> 600
            5 -> 1000
            else -> 1500 + ((level - 6) * 500)
        }
        val nextLevelThreshold = when (level) {
            1 -> 100
            2 -> 300
            3 -> 600
            4 -> 1000
            5 -> 1500
            else -> 1500 + ((level - 5) * 500)
        }
        val levelRange = nextLevelThreshold - currentLevelThreshold
        val currentProgress = totalPoints - currentLevelThreshold
        return if (levelRange > 0) currentProgress.toFloat() / levelRange else 1f
    }
}
