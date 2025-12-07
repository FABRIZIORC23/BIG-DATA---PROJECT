package com.example.edumanager.utils

import android.content.Context
import com.example.edumanager.dialogs.AchievementDialog
import com.example.edumanager.models.Achievement
import com.example.edumanager.models.UserStats
import com.google.firebase.auth.FirebaseAuth
import com.google.firebase.firestore.FirebaseFirestore
import java.text.SimpleDateFormat
import java.util.*

object GamificationManager {

    private val db = FirebaseFirestore.getInstance()
    private val auth = FirebaseAuth.getInstance()

    // Point values for different actions
    const val POINTS_CREATE_COURSE = 50
    const val POINTS_CREATE_ASSIGNMENT = 30
    const val POINTS_COMPLETE_ASSIGNMENT_ON_TIME = 100
    const val POINTS_COMPLETE_ASSIGNMENT_LATE = 50
    const val POINTS_DAILY_LOGIN = 10
    const val POINTS_STREAK_BONUS = 200

    fun awardPoints(
        context: Context,
        points: Int,
        action: String,
        onComplete: ((UserStats) -> Unit)? = null
    ) {
        val uid = auth.currentUser?.uid ?: return

        val statsRef = db.collection("user_stats").document(uid)
        
        db.runTransaction { transaction ->
            val snapshot = transaction.get(statsRef)
            val currentStats = if (snapshot.exists()) {
                snapshot.toObject(UserStats::class.java) ?: UserStats(userId = uid)
            } else {
                UserStats(userId = uid)
            }

            // Update stats based on action
            val updatedStats = when (action) {
                "create_course" -> currentStats.copy(
                    totalPoints = currentStats.totalPoints + points,
                    coursesCreated = currentStats.coursesCreated + 1
                )
                "create_assignment" -> currentStats.copy(
                    totalPoints = currentStats.totalPoints + points,
                    assignmentsCreated = currentStats.assignmentsCreated + 1
                )
                "complete_assignment" -> currentStats.copy(
                    totalPoints = currentStats.totalPoints + points,
                    assignmentsCompleted = currentStats.assignmentsCompleted + 1
                )
                "complete_assignment_on_time" -> currentStats.copy(
                    totalPoints = currentStats.totalPoints + points,
                    assignmentsCompleted = currentStats.assignmentsCompleted + 1,
                    assignmentsOnTime = currentStats.assignmentsOnTime + 1
                )
                "daily_login" -> updateStreak(currentStats, points)
                else -> currentStats.copy(totalPoints = currentStats.totalPoints + points)
            }

            // Recalculate level
            val finalStats = updatedStats.copy(level = updatedStats.calculateLevel())

            transaction.set(statsRef, finalStats)
            finalStats
        }.addOnSuccessListener { stats ->
            checkAchievements(context, stats)
            onComplete?.invoke(stats)
        }
    }

    private fun updateStreak(stats: UserStats, points: Int): UserStats {
        val today = SimpleDateFormat("yyyy-MM-dd", Locale.getDefault()).format(Date())
        val yesterday = SimpleDateFormat("yyyy-MM-dd", Locale.getDefault()).format(
            Date(System.currentTimeMillis() - 86400000)
        )

        val newStreak = when {
            stats.lastLoginDate == yesterday -> stats.currentStreak + 1
            stats.lastLoginDate == today -> stats.currentStreak
            else -> 1
        }

        val streakBonus = if (newStreak % 7 == 0) POINTS_STREAK_BONUS else 0

        return stats.copy(
            totalPoints = stats.totalPoints + points + streakBonus,
            currentStreak = newStreak,
            longestStreak = maxOf(newStreak, stats.longestStreak),
            lastLoginDate = today
        )
    }

    fun checkAchievements(context: Context, stats: UserStats) {
        val allAchievements = Achievement.getAllAchievements()
        
        for (achievement in allAchievements) {
            if (achievement.id in stats.unlockedAchievements) continue

            val shouldUnlock = when (achievement.id) {
                "first_course" -> stats.coursesCreated >= 1
                "organizer" -> stats.coursesCreated >= 5
                "planner" -> stats.assignmentsCreated >= 1
                "responsible" -> stats.assignmentsCompleted >= 5
                "dedicated" -> stats.currentStreak >= 7
                "master" -> stats.level >= 5
                "perfectionist" -> stats.assignmentsOnTime >= 10
                "early_bird" -> stats.assignmentsOnTime >= 1
                else -> false
            }

            if (shouldUnlock) {
                unlockAchievement(context, stats.userId, achievement)
            }
        }
    }

    private fun unlockAchievement(context: Context, userId: String, achievement: Achievement) {
        val statsRef = db.collection("user_stats").document(userId)
        
        db.runTransaction { transaction ->
            val snapshot = transaction.get(statsRef)
            val stats = snapshot.toObject(UserStats::class.java) ?: return@runTransaction
            
            if (achievement.id !in stats.unlockedAchievements) {
                val updatedAchievements = stats.unlockedAchievements + achievement.id
                val updatedStats = stats.copy(
                    unlockedAchievements = updatedAchievements,
                    totalPoints = stats.totalPoints + achievement.pointsRequired
                )
                transaction.set(statsRef, updatedStats)
            }
        }.addOnSuccessListener {
            // Show achievement unlock dialog
            AchievementDialog.show(context, achievement)
        }
    }

    fun getUserStats(onSuccess: (UserStats) -> Unit, onFailure: (Exception) -> Unit = {}) {
        val uid = auth.currentUser?.uid ?: return

        db.collection("user_stats").document(uid)
            .get()
            .addOnSuccessListener { doc ->
                val stats = if (doc.exists()) {
                    doc.toObject(UserStats::class.java) ?: UserStats(userId = uid)
                } else {
                    UserStats(userId = uid)
                }
                onSuccess(stats)
            }
            .addOnFailureListener { onFailure(it) }
    }

    fun initializeUserStats(userId: String) {
        val statsRef = db.collection("user_stats").document(userId)
        statsRef.get().addOnSuccessListener { doc ->
            if (!doc.exists()) {
                statsRef.set(UserStats(userId = userId))
            }
        }
    }
}
