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
import com.example.edumanager.adapters.CourseAdapter
import com.example.edumanager.data.FirebaseManager
import com.example.edumanager.databinding.FragmentCourseListBinding
import com.example.edumanager.models.Course
import com.google.firebase.auth.FirebaseAuth
import com.google.firebase.firestore.FirebaseFirestore

class CourseListFragment : Fragment() {

    private var _binding: FragmentCourseListBinding? = null
    private val binding get() = _binding!!
    private val db = FirebaseFirestore.getInstance()
    private val auth = FirebaseAuth.getInstance()

    override fun onCreateView(
        inflater: LayoutInflater, container: ViewGroup?,
        savedInstanceState: Bundle?
    ): View {
        _binding = FragmentCourseListBinding.inflate(inflater, container, false)
        return binding.root
    }

    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)

        binding.recyclerView.layoutManager = LinearLayoutManager(context)

        // FAB click listener
        binding.fabAddCourse.setOnClickListener {
            startActivity(Intent(requireContext(), AddCourseActivity::class.java))
        }

        loadCourses()
    }

    override fun onResume() {
        super.onResume()
        loadCourses() // Reload when returning from AddCourseActivity
    }

    private fun loadCourses() {
        val uid = auth.currentUser?.uid ?: return

        FirebaseManager.getUserRole(uid,
            onSuccess = { role ->
                // Check if fragment is still attached
                if (_binding == null) return@getUserRole
                
                if (role == "teacher") {
                    // Show FAB for professors to add courses
                    binding.fabAddCourse.visibility = View.VISIBLE
                    loadProfessorCourses()
                } else {
                    // Show FAB for students
                    binding.fabAddCourse.visibility = View.VISIBLE
                    loadStudentCourses(uid)
                }
            },
            onFailure = { showError(it) }
        )
    }

    private fun loadProfessorCourses() {
        FirebaseManager.getCoursesForProfessor(
            onSuccess = { coursesData -> updateUI(coursesData) },
            onFailure = { showError(it) }
        )
    }

    private fun loadStudentCourses(studentId: String) {
        // Load courses created by this student
        db.collection("courses")
            .whereEqualTo("studentId", studentId)
            .get()
            .addOnSuccessListener { documents ->
                val coursesData = documents.map { doc ->
                    mapOf(
                        "id" to (doc.getString("id") ?: ""),
                        "name" to (doc.getString("name") ?: ""),
                        "description" to (doc.getString("description") ?: ""),
                        "professorId" to (doc.getString("professorId") ?: ""),
                        "studentId" to (doc.getString("studentId") ?: ""),
                        "imageUrl" to (doc.getString("imageUrl") ?: "")
                    )
                }
                updateUI(coursesData)
            }
            .addOnFailureListener { showError(it) }
    }

    private fun updateUI(coursesData: List<Map<String, Any>>) {
        if (_binding == null) return // Fragment destroyed
        
        val courses = coursesData.map { data ->
            Course(
                id = data["id"] as? String ?: "",
                name = data["name"] as? String ?: "",
                description = data["description"] as? String ?: "",
                professorId = data["professorId"] as? String ?: "",
                studentId = data["studentId"] as? String ?: "",
                imageUrl = data["imageUrl"] as? String
            )
        }
        binding.recyclerView.adapter = CourseAdapter(courses)
    }

    private fun showError(exception: Exception) {
        context?.let {
            Toast.makeText(it, "Error: ${exception.message}", Toast.LENGTH_SHORT).show()
        }
    }

    override fun onDestroyView() {
        super.onDestroyView()
        _binding = null
    }
}
