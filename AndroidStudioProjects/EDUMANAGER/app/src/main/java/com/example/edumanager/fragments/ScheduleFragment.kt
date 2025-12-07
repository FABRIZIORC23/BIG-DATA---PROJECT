package com.example.edumanager.fragments

import android.content.Intent
import android.graphics.Color
import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.TextView
import androidx.cardview.widget.CardView
import androidx.fragment.app.Fragment
import com.example.edumanager.AddScheduleActivity
import com.example.edumanager.R
import com.example.edumanager.models.Schedule
import com.google.android.material.floatingactionbutton.FloatingActionButton
import com.google.firebase.auth.FirebaseAuth
import com.google.firebase.firestore.FirebaseFirestore
import android.widget.LinearLayout
import android.widget.ScrollView

class ScheduleFragment : Fragment() {

    private val auth = FirebaseAuth.getInstance()
    private val db = FirebaseFirestore.getInstance()
    private val schedules = mutableListOf<Schedule>()

    override fun onCreateView(
        inflater: LayoutInflater,
        container: ViewGroup?,
        savedInstanceState: Bundle?
    ): View? {
        val view = inflater.inflate(R.layout.fragment_schedule, container, false)
        
        val fab = view.findViewById<FloatingActionButton>(R.id.fabAddSchedule)
        fab?.setOnClickListener {
            startActivity(Intent(requireContext(), AddScheduleActivity::class.java))
        }
        
        return view
    }

    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)
        loadSchedules()
    }

    override fun onResume() {
        super.onResume()
        loadSchedules()
    }

    private fun loadSchedules() {
        val uid = auth.currentUser?.uid ?: return

        db.collection("schedules")
            .whereEqualTo("professorId", uid)
            .get()
            .addOnSuccessListener { documents ->
                schedules.clear()
                for (doc in documents) {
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
                displaySchedules()
            }
    }

    private fun displaySchedules() {
        val container = view?.findViewById<LinearLayout>(R.id.scheduleContainer) ?: return
        container.removeAllViews()

        if (schedules.isEmpty()) {
            val emptyView = TextView(requireContext())
            emptyView.text = "No hay horarios. Tap + para agregar"
            emptyView.textSize = 16f
            emptyView.setPadding(32, 32, 32, 32)
            emptyView.gravity = android.view.Gravity.CENTER
            container.addView(emptyView)
            return
        }

        // Group by day
        val schedulesByDay = schedules.groupBy { it.dayOfWeek }

        for (day in Schedule.DAYS_OF_WEEK) {
            val daySchedules = schedulesByDay[day] ?: continue

            // Day header
            val dayHeader = TextView(requireContext())
            dayHeader.text = day
            dayHeader.textSize = 18f
            dayHeader.setTypeface(null, android.graphics.Typeface.BOLD)
            dayHeader.setPadding(16, 24, 16, 8)
            container.addView(dayHeader)

            // Schedule cards for this day
            for (schedule in daySchedules.sortedBy { it.startTime }) {
                val card = createScheduleCard(schedule)
                container.addView(card)
            }
        }
    }

    private fun createScheduleCard(schedule: Schedule): CardView {
        val card = CardView(requireContext())
        val params = LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        )
        params.setMargins(16, 8, 16, 8)
        card.layoutParams = params
        card.radius = 12f
        card.cardElevation = 4f
        card.setCardBackgroundColor(Color.parseColor(schedule.color))

        val contentLayout = LinearLayout(requireContext())
        contentLayout.orientation = LinearLayout.VERTICAL
        contentLayout.setPadding(16, 16, 16, 16)

        // Course name
        val courseName = TextView(requireContext())
        courseName.text = schedule.courseName
        courseName.textSize = 18f
        courseName.setTypeface(null, android.graphics.Typeface.BOLD)
        courseName.setTextColor(Color.WHITE)
        contentLayout.addView(courseName)

        // Time
        val time = TextView(requireContext())
        time.text = "${schedule.startTime} - ${schedule.endTime}"
        time.textSize = 14f
        time.setTextColor(Color.WHITE)
        contentLayout.addView(time)

        // Classroom
        val classroom = TextView(requireContext())
        classroom.text = "📍 ${schedule.classroom}"
        classroom.textSize = 14f
        classroom.setTextColor(Color.WHITE)
        contentLayout.addView(classroom)

        card.addView(contentLayout)
        return card
    }
}
