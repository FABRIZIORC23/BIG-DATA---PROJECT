package com.example.edumanager.adapters

import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.ImageView
import android.widget.TextView
import androidx.recyclerview.widget.RecyclerView
import com.example.edumanager.R
import com.example.edumanager.models.Course

class CourseAdapter(private val courses: List<Course>) : RecyclerView.Adapter<CourseAdapter.CourseViewHolder>() {

    class CourseViewHolder(view: View) : RecyclerView.ViewHolder(view) {
        val ivCourseImage: ImageView = view.findViewById(R.id.ivCourseImage)
        val tvName: TextView = view.findViewById(R.id.tvCourseName)
        val tvDescription: TextView = view.findViewById(R.id.tvCourseDescription)
    }

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): CourseViewHolder {
        val view = LayoutInflater.from(parent.context)
            .inflate(R.layout.item_course, parent, false)
        return CourseViewHolder(view)
    }

    override fun onBindViewHolder(holder: CourseViewHolder, position: Int) {
        val course = courses[position]
        holder.tvName.text = course.name
        holder.tvDescription.text = course.description
        
        // Load image if available
        if (!course.imageUrl.isNullOrEmpty()) {
            // For now, show placeholder. You can use Glide/Picasso for actual loading:
            // Glide.with(holder.itemView.context).load(course.imageUrl).into(holder.ivCourseImage)
            holder.ivCourseImage.setImageResource(R.drawable.carousel_1) // Placeholder
        } else {
            holder.ivCourseImage.setImageResource(R.drawable.carousel_1)
        }
    }

    override fun getItemCount() = courses.size
}
