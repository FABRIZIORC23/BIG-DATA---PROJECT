package com.example.edumanager.fragments

import android.content.Intent
import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.TextView
import androidx.fragment.app.Fragment
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.example.edumanager.AddAssignmentActivity
import com.example.edumanager.R
import com.example.edumanager.models.Assignment
import com.google.android.material.floatingactionbutton.FloatingActionButton
import com.google.firebase.Timestamp
import com.google.firebase.auth.FirebaseAuth
import com.google.firebase.firestore.FirebaseFirestore
import java.text.SimpleDateFormat
import java.util.*

class AssignmentsFragment : Fragment() {

    private lateinit var recyclerView: RecyclerView
    private lateinit var emptyView: TextView
    private lateinit var fabAddAssignment: FloatingActionButton
    private val assignments = mutableListOf<Assignment>()
    private val db = FirebaseFirestore.getInstance()
    private val auth = FirebaseAuth.getInstance()

    override fun onCreateView(
        inflater: LayoutInflater, container: ViewGroup?,
        savedInstanceState: Bundle?
    ): View? {
        val view = inflater.inflate(R.layout.fragment_assignments, container, false)
        
        recyclerView = view.findViewById(R.id.recyclerViewAssignments)
        emptyView = view.findViewById(R.id.tvEmptyAssignments)
        fabAddAssignment = view.findViewById(R.id.fabAddAssignment)
        
        recyclerView.layoutManager = LinearLayoutManager(requireContext())
        
        fabAddAssignment.setOnClickListener {
            startActivity(Intent(requireContext(), AddAssignmentActivity::class.java))
        }
        
        loadAssignments()
        
        return view
    }

    override fun onResume() {
        super.onResume()
        loadAssignments() // Reload when returning from AddAssignmentActivity
    }

    private fun loadAssignments() {
        val uid = auth.currentUser?.uid ?: return
        
        // Load assignments from Firestore
        db.collection("assignments")
            .whereEqualTo("studentId", uid)
            .get()
            .addOnSuccessListener { documents ->
                assignments.clear()
                for (doc in documents) {
                    val assignment = doc.toObject(Assignment::class.java)
                    assignments.add(assignment)
                }
                
                if (assignments.isEmpty()) {
                    // Show sample data for demo
                    assignments.addAll(getSampleAssignments())
                }
                
                updateUI()
            }
            .addOnFailureListener {
                // Show sample data on error
                assignments.addAll(getSampleAssignments())
                updateUI()
            }
    }

    private fun getSampleAssignments(): List<Assignment> {
        return listOf(
            Assignment(
                id = "1",
                title = "Tarea de Matemáticas",
                description = "Resolver ejercicios del capítulo 5",
                courseName = "Matemáticas Avanzadas",
                dueDate = Timestamp(Date(System.currentTimeMillis() + 86400000 * 3)),
                submitted = false
            ),
            Assignment(
                id = "2",
                title = "Ensayo de Historia",
                description = "Escribir sobre la Revolución Industrial",
                courseName = "Historia Mundial",
                dueDate = Timestamp(Date(System.currentTimeMillis() + 86400000 * 7)),
                submitted = true,
                grade = 95.0
            ),
            Assignment(
                id = "3",
                title = "Proyecto de Programación",
                description = "Desarrollar una aplicación móvil",
                courseName = "Desarrollo de Apps",
                dueDate = Timestamp(Date(System.currentTimeMillis() + 86400000 * 14)),
                submitted = false
            )
        )
    }

    private fun updateUI() {
        if (assignments.isEmpty()) {
            recyclerView.visibility = View.GONE
            emptyView.visibility = View.VISIBLE
        } else {
            recyclerView.visibility = View.VISIBLE
            emptyView.visibility = View.GONE
            recyclerView.adapter = AssignmentAdapter(assignments)
        }
    }

    // Simple adapter
    inner class AssignmentAdapter(private val items: List<Assignment>) : 
        RecyclerView.Adapter<AssignmentAdapter.ViewHolder>() {

        inner class ViewHolder(view: View) : RecyclerView.ViewHolder(view) {
            val title: TextView = view.findViewById(R.id.tvAssignmentTitle)
            val course: TextView = view.findViewById(R.id.tvAssignmentCourse)
            val dueDate: TextView = view.findViewById(R.id.tvAssignmentDueDate)
            val status: TextView = view.findViewById(R.id.tvAssignmentStatus)
        }

        override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): ViewHolder {
            val view = LayoutInflater.from(parent.context)
                .inflate(R.layout.item_assignment, parent, false)
            return ViewHolder(view)
        }

        override fun onBindViewHolder(holder: ViewHolder, position: Int) {
            val assignment = items[position]
            holder.title.text = assignment.title
            holder.course.text = assignment.courseName
            
            assignment.dueDate?.let {
                val sdf = SimpleDateFormat("dd MMM yyyy", Locale.getDefault())
                holder.dueDate.text = "Vence: ${sdf.format(it.toDate())}"
            }
            
            holder.status.text = if (assignment.submitted) {
                "✓ Entregado${assignment.grade?.let { " - $it%" } ?: ""}"
            } else {
                "Pendiente"
            }
            holder.status.setTextColor(
                if (assignment.submitted) 0xFF4CAF50.toInt() else 0xFFFF9800.toInt()
            )
        }

        override fun getItemCount() = items.size
    }
}
