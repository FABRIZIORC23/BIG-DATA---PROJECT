package com.example.edumanager.models

import com.google.firebase.Timestamp
import java.util.Date

data class Week(
    val weekNumber: Int,
    val startDate: Date,
    val endDate: Date,
    val courses: List<CourseSchedule> = emptyList(),
    val isCurrentWeek: Boolean = false,
    val progressPercentage: Float = 0f,
    var isExpanded: Boolean = false
)

data class CourseSchedule(
    val course: Course,
    val schedules: List<Schedule>
)
