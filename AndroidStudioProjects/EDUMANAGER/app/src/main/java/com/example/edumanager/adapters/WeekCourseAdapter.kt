package com.example.edumanager.adapters

import android.graphics.Color
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.TextView
import androidx.recyclerview.widget.RecyclerView
import com.example.edumanager.R
import com.example.edumanager.models.CourseSchedule

class WeekCourseAdapter(
    private val courseSchedules: List<CourseSchedule>
) : RecyclerView.Adapter<WeekCourseAdapter.CourseViewHolder>() {

    class CourseViewHolder(view: View) : RecyclerView.ViewHolder(view) {
        val colorBar: View = view.findViewById(R.id.colorBar)
        val tvCourseName: TextView = view.findViewById(R.id.tvCourseName)
        val tvScheduleInfo: TextView = view.findViewById(R.id.tvScheduleInfo)
        val tvClassroom: TextView = view.findViewById(R.id.tvClassroom)
    }

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): CourseViewHolder {
        val view = LayoutInflater.from(parent.context)
            .inflate(R.layout.item_week_course, parent, false)
        return CourseViewHolder(view)
    }

    override fun onBindViewHolder(holder: CourseViewHolder, position: Int) {
        val courseSchedule = courseSchedules[position]
        val course = courseSchedule.course
        val schedules = courseSchedule.schedules

        holder.tvCourseName.text = course.name

        // Set color bar
        if (schedules.isNotEmpty()) {
            holder.colorBar.setBackgroundColor(Color.parseColor(schedules[0].color))
        }

        // Build schedule info
        if (schedules.isNotEmpty()) {
            val days = schedules.map { it.dayOfWeek.take(3) }.distinct().joinToString(", ")
            val times = schedules.map { "${it.startTime} - ${it.endTime}" }.distinct()
            holder.tvScheduleInfo.text = "🕐 $days: ${times.joinToString(", ")}"
            
            val classrooms = schedules.map { it.classroom }.distinct().joinToString(", ")
            holder.tvClassroom.text = "📍 $classrooms"
        } else {
            holder.tvScheduleInfo.text = "Sin horarios programados"
            holder.tvClassroom.visibility = View.GONE
        }
    }

    override fun getItemCount() = courseSchedules.size
}
