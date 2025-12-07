package com.example.edumanager.fragments

import android.content.Intent
import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.Toast
import androidx.fragment.app.Fragment
import androidx.recyclerview.widget.LinearLayoutManager
import com.example.edumanager.AddCourseActivity
import com.example.edumanager.R
import com.example.edumanager.adapters.CourseAdapter
import com.example.edumanager.models.Course
import com.google.android.material.floatingactionbutton.FloatingActionButton
import com.google.firebase.auth.FirebaseAuth
import com.google.firebase.firestore.FirebaseFirestore
import androidx.recyclerview.widget.RecyclerView

class ProfessorCoursesFragment : Fragment() {

    private val auth = FirebaseAuth.getInstance()
    private val db = FirebaseFirestore.getInstance()
    private lateinit var recyclerView: RecyclerView
    private lateinit var fab: FloatingActionButton

    override fun onCreateView(
        inflater: LayoutInflater,
        container: ViewGroup?,
        savedInstanceState: Bundle?
    ): View? {
        val view = inflater.inflate(R.layout.fragment_course_list, container, false)
        
        recyclerView = view.findViewById(R.id.recyclerView)
        fab = view.findViewById(R.id.fabAddCourse)
        
        recyclerView.layoutManager = LinearLayoutManager(context)
        
        fab.setOnClickListener {
            startActivity(Intent(requireContext(), AddCourseActivity::class.java))
        }
        
        return view
    }

    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)
        loadProfessorCourses()
    }

    override fun onResume() {
        super.onResume()
        loadProfessorCourses()
    }

    private fun loadProfessorCourses() {
        val uid = auth.currentUser?.uid ?: return

        db.collection("courses")
            .whereEqualTo("professorId", uid)
            .get()
            .addOnSuccessListener { documents ->
                val courses = documents.map { doc ->
                    Course(
                        id = doc.getString("id") ?: "",
                        name = doc.getString("name") ?: "",
                        description = doc.getString("description") ?: "",
                        professorId = doc.getString("professorId") ?: "",
                        studentId = doc.getString("studentId") ?: "",
                        imageUrl = doc.getString("imageUrl")
                    )
                }
                
                if (courses.isEmpty()) {
                    // Show empty adapter to avoid RecyclerView warning
                    recyclerView.adapter = CourseAdapter(emptyList())
                } else {
                    recyclerView.adapter = CourseAdapter(courses)
                }
            }
            .addOnFailureListener {
                Toast.makeText(requireContext(), "Error cargando cursos: ${it.message}", Toast.LENGTH_SHORT).show()
                // Show empty adapter to avoid RecyclerView warning
                recyclerView.adapter = CourseAdapter(emptyList())
            }
    }
}
