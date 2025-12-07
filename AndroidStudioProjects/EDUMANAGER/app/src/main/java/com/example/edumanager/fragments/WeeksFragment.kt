package com.example.edumanager.fragments

import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.ProgressBar
import android.widget.TextView
import androidx.fragment.app.Fragment
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.example.edumanager.R
import com.example.edumanager.adapters.WeekAdapter
import com.example.edumanager.models.Course
import com.example.edumanager.models.CourseSchedule
import com.example.edumanager.models.Schedule
import com.example.edumanager.models.Week
import com.google.android.material.floatingactionbutton.FloatingActionButton
import com.google.firebase.auth.FirebaseAuth
import com.google.firebase.firestore.FirebaseFirestore
import java.util.*

class WeeksFragment : Fragment() {

    private val auth = FirebaseAuth.getInstance()
    private val db = FirebaseFirestore.getInstance()
    
    private lateinit var rvWeeks: RecyclerView
    private lateinit var progressBar: ProgressBar
    private lateinit var tvEmptyState: TextView
    private lateinit var fabCurrentWeek: FloatingActionButton
    
    private val courses = mutableListOf<Course>()
    private val schedules = mutableListOf<Schedule>()
    private val weeks = mutableListOf<Week>()

    override fun onCreateView(
        inflater: LayoutInflater, container: ViewGroup?,
        savedInstanceState: Bundle?
    ): View? {
        val view = inflater.inflate(R.layout.fragment_weeks, container, false)
        
        rvWeeks = view.findViewById(R.id.rvWeeks)
        progressBar = view.findViewById(R.id.progressBar)
        tvEmptyState = view.findViewById(R.id.tvEmptyState)
        fabCurrentWeek = view.findViewById(R.id.fabCurrentWeek)
        
        rvWeeks.layoutManager = LinearLayoutManager(requireContext())
        
        fabCurrentWeek.setOnClickListener {
            scrollToCurrentWeek()
        }
        
        loadData()
        
        return view
    }

    override fun onResume() {
        super.onResume()
        loadData()
    }

    private fun loadData() {
        val uid = auth.currentUser?.uid ?: return
        
        progressBar.visibility = View.VISIBLE
        rvWeeks.visibility = View.GONE
        tvEmptyState.visibility = View.GONE
        
        // Load courses
        db.collection("courses")
            .whereEqualTo("professorId", uid)
            .get()
            .addOnSuccessListener { courseDocs ->
                courses.clear()
                for (doc in courseDocs) {
                    val course = Course(
                        id = doc.getString("id") ?: "",
                        name = doc.getString("name") ?: "",
                        description = doc.getString("description") ?: "",
                        professorId = doc.getString("professorId") ?: "",
                        studentId = doc.getString("studentId") ?: "",
                        imageUrl = doc.getString("imageUrl")
                    )
                    courses.add(course)
                }
                
                // Also load student courses
                db.collection("courses")
                    .whereEqualTo("studentId", uid)
                    .get()
                    .addOnSuccessListener { studentCourseDocs ->
                        for (doc in studentCourseDocs) {
                            val course = Course(
                                id = doc.getString("id") ?: "",
                                name = doc.getString("name") ?: "",
                                description = doc.getString("description") ?: "",
                                professorId = doc.getString("professorId") ?: "",
                                studentId = doc.getString("studentId") ?: "",
                                imageUrl = doc.getString("imageUrl")
                            )
                            courses.add(course)
                        }
                        
                        loadSchedules()
                    }
            }
            .addOnFailureListener {
                progressBar.visibility = View.GONE
                tvEmptyState.visibility = View.VISIBLE
            }
    }

    private fun loadSchedules() {
        val uid = auth.currentUser?.uid ?: return
        
        db.collection("schedules")
            .whereEqualTo("professorId", uid)
            .get()
            .addOnSuccessListener { docs ->
                schedules.clear()
                for (doc in docs) {
                    val schedule = Schedule(
                        id = doc.getString("id") ?: "",
                        professorId = doc.getString("professorId") ?: "",
                        courseId = doc.getString("courseId") ?: "",
                        courseName = doc.getString("courseName") ?: "",
                        dayOfWeek = doc.getString("dayOfWeek") ?: "",
                        startTime = doc.getString("startTime") ?: "",
                        endTime = doc.getString("endTime") ?: "",
                        classroom = doc.getString("classroom") ?: "",
                        color = doc.getString("color") ?: "#1976D2"
                    )
                    schedules.add(schedule)
                }
                
                generateWeeks()
            }
            .addOnFailureListener {
                progressBar.visibility = View.GONE
                tvEmptyState.visibility = View.VISIBLE
            }
    }

    private fun generateWeeks() {
        weeks.clear()
        
        val calendar = Calendar.getInstance()
        val today = calendar.time
        
        // Start from the beginning of the current month or a fixed semester start
        calendar.set(Calendar.DAY_OF_MONTH, 1)
        val semesterStart = calendar.time
        
        for (weekNum in 1..16) {
            calendar.time = semesterStart
            calendar.add(Calendar.WEEK_OF_YEAR, weekNum - 1)
            
            val weekStart = calendar.time
            calendar.add(Calendar.DAY_OF_WEEK, 6)
            val weekEnd = calendar.time
            
            // Check if this is the current week
            val isCurrentWeek = today >= weekStart && today <= weekEnd
            
            // Calculate progress (0-100%)
            val progress = if (today > weekEnd) {
                100f
            } else if (today < weekStart) {
                0f
            } else {
                val totalDays = ((weekEnd.time - weekStart.time) / (1000 * 60 * 60 * 24)).toFloat()
                val daysPassed = ((today.time - weekStart.time) / (1000 * 60 * 60 * 24)).toFloat()
                (daysPassed / totalDays * 100).coerceIn(0f, 100f)
            }
            
            // Map ALL courses to this week (courses run throughout the semester)
            // Only include courses that have at least one schedule
            val weekCourses = courses.mapNotNull { course ->
                val courseSchedules = schedules.filter { it.courseId == course.id }
                if (courseSchedules.isNotEmpty()) {
                    CourseSchedule(course, courseSchedules)
                } else {
                    null
                }
            }
            
            val week = Week(
                weekNumber = weekNum,
                startDate = weekStart,
                endDate = weekEnd,
                courses = weekCourses,
                isCurrentWeek = isCurrentWeek,
                progressPercentage = progress,
                isExpanded = isCurrentWeek // Auto-expand current week
            )
            
            weeks.add(week)
        }
        
        displayWeeks()
    }

    private fun displayWeeks() {
        progressBar.visibility = View.GONE
        
        if (weeks.isEmpty() || courses.isEmpty()) {
            tvEmptyState.visibility = View.VISIBLE
            rvWeeks.visibility = View.GONE
        } else {
            tvEmptyState.visibility = View.GONE
            rvWeeks.visibility = View.VISIBLE
            rvWeeks.adapter = WeekAdapter(weeks)
            
            // Scroll to current week
            scrollToCurrentWeek()
        }
    }

    private fun scrollToCurrentWeek() {
        val currentWeekIndex = weeks.indexOfFirst { it.isCurrentWeek }
        if (currentWeekIndex != -1) {
            rvWeeks.smoothScrollToPosition(currentWeekIndex)
        }
    }
}

