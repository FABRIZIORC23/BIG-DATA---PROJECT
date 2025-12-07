package com.example.edumanager.adapters

import android.animation.ValueAnimator
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.TextView
import androidx.cardview.widget.CardView
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.example.edumanager.R
import com.example.edumanager.models.Week
import java.text.SimpleDateFormat
import java.util.Locale

class WeekAdapter(
    private val weeks: List<Week>
) : RecyclerView.Adapter<WeekAdapter.WeekViewHolder>() {

    class WeekViewHolder(view: View) : RecyclerView.ViewHolder(view) {
        val cardWeek: CardView = view.findViewById(R.id.cardWeek)
        val weekHeader: LinearLayout = view.findViewById(R.id.weekHeader)
        val tvWeekNumber: TextView = view.findViewById(R.id.tvWeekNumber)
        val tvCurrentWeekBadge: TextView = view.findViewById(R.id.tvCurrentWeekBadge)
        val ivExpandIcon: ImageView = view.findViewById(R.id.ivExpandIcon)
        val tvWeekDates: TextView = view.findViewById(R.id.tvWeekDates)
        val progressWeek: ProgressBar = view.findViewById(R.id.progressWeek)
        val tvProgressPercentage: TextView = view.findViewById(R.id.tvProgressPercentage)
        val tvCourseCount: TextView = view.findViewById(R.id.tvCourseCount)
        val expandableContent: LinearLayout = view.findViewById(R.id.expandableContent)
        val rvWeekCourses: RecyclerView = view.findViewById(R.id.rvWeekCourses)
        val tvNoCourses: TextView = view.findViewById(R.id.tvNoCourses)
    }

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): WeekViewHolder {
        val view = LayoutInflater.from(parent.context)
            .inflate(R.layout.item_week_card, parent, false)
        return WeekViewHolder(view)
    }

    override fun onBindViewHolder(holder: WeekViewHolder, position: Int) {
        val week = weeks[position]
        val dateFormat = SimpleDateFormat("d MMM", Locale("es", "ES"))

        // Set week number
        holder.tvWeekNumber.text = "Semana ${week.weekNumber}"

        // Show current week badge
        if (week.isCurrentWeek) {
            holder.tvCurrentWeekBadge.visibility = View.VISIBLE
            holder.cardWeek.setCardBackgroundColor(
                holder.itemView.context.getColor(android.R.color.holo_blue_light).let {
                    android.graphics.Color.argb(30, 
                        android.graphics.Color.red(it),
                        android.graphics.Color.green(it),
                        android.graphics.Color.blue(it))
                }
            )
        } else {
            holder.tvCurrentWeekBadge.visibility = View.GONE
            holder.cardWeek.setCardBackgroundColor(
                holder.itemView.context.getColor(android.R.color.white)
            )
        }

        // Set dates
        holder.tvWeekDates.text = "${dateFormat.format(week.startDate)} - ${dateFormat.format(week.endDate)}"

        // Set progress
        holder.progressWeek.progress = week.progressPercentage.toInt()
        holder.tvProgressPercentage.text = "${week.progressPercentage.toInt()}%"

        // Set course count
        val courseCount = week.courses.size
        holder.tvCourseCount.text = "📚 $courseCount curso${if (courseCount != 1) "s" else ""} activo${if (courseCount != 1) "s" else ""}"

        // Setup courses RecyclerView
        if (week.courses.isNotEmpty()) {
            holder.rvWeekCourses.visibility = View.VISIBLE
            holder.tvNoCourses.visibility = View.GONE
            holder.rvWeekCourses.layoutManager = LinearLayoutManager(holder.itemView.context)
            holder.rvWeekCourses.adapter = WeekCourseAdapter(week.courses)
        } else {
            holder.rvWeekCourses.visibility = View.GONE
            holder.tvNoCourses.visibility = View.VISIBLE
        }

        // Set initial expand state
        holder.expandableContent.visibility = if (week.isExpanded) View.VISIBLE else View.GONE
        holder.ivExpandIcon.rotation = if (week.isExpanded) 180f else 0f

        // Click listener for expand/collapse
        holder.weekHeader.setOnClickListener {
            week.isExpanded = !week.isExpanded
            
            if (week.isExpanded) {
                expand(holder.expandableContent, holder.ivExpandIcon)
            } else {
                collapse(holder.expandableContent, holder.ivExpandIcon)
            }
        }
    }

    override fun getItemCount() = weeks.size

    private fun expand(view: View, icon: ImageView) {
        view.visibility = View.VISIBLE
        
        // Rotate icon
        icon.animate()
            .rotation(180f)
            .setDuration(300)
            .start()
    }

    private fun collapse(view: View, icon: ImageView) {
        // Rotate icon
        icon.animate()
            .rotation(0f)
            .setDuration(300)
            .start()
        
        view.visibility = View.GONE
    }
}
