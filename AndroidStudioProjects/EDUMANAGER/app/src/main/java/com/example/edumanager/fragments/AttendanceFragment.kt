package com.example.edumanager.fragments

import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.*
import androidx.fragment.app.Fragment
import com.example.edumanager.R
import com.example.edumanager.models.Course
import com.google.firebase.auth.FirebaseAuth
import com.google.firebase.firestore.FirebaseFirestore

class AttendanceFragment : Fragment() {

    private val auth = FirebaseAuth.getInstance()
    private val db = FirebaseFirestore.getInstance()
    private val courses = mutableListOf<Course>()

    override fun onCreateView(
        inflater: LayoutInflater,
        container: ViewGroup?,
        savedInstanceState: Bundle?
    ): View? {
        val view = inflater.inflate(R.layout.fragment_attendance, container, false)
        
        val spinnerCourse = view.findViewById<Spinner>(R.id.spinnerCourse)
        val btnTakeAttendance = view.findViewById<Button>(R.id.btnTakeAttendance)
        val studentsContainer = view.findViewById<LinearLayout>(R.id.studentsContainer)
        
        loadProfessorCourses(spinnerCourse)
        
        btnTakeAttendance?.setOnClickListener {
            if (courses.isNotEmpty()) {
                val selectedCourse = courses[spinnerCourse.selectedItemPosition]
                Toast.makeText(requireContext(), "Tomando asistencia para: ${selectedCourse.name}", Toast.LENGTH_SHORT).show()
                // Here you can add logic to show students and mark attendance
            }
        }
        
        return view
    }

    private fun loadProfessorCourses(spinner: Spinner) {
        val uid = auth.currentUser?.uid ?: return

        db.collection("courses")
            .whereEqualTo("professorId", uid)
            .get()
            .addOnSuccessListener { documents ->
                courses.clear()
                
                if (documents.isEmpty) {
                    Toast.makeText(requireContext(), "No tienes cursos creados", Toast.LENGTH_LONG).show()
                    return@addOnSuccessListener
                }
                
                for (doc in documents) {
                    val course = Course(
                        id = doc.getString("id") ?: "",
                        name = doc.getString("name") ?: "",
                        description = doc.getString("description") ?: "",
                        professorId = doc.getString("professorId") ?: ""
                    )
                    courses.add(course)
                }
                
                val courseNames = courses.map { it.name }
                val adapter = ArrayAdapter(requireContext(), android.R.layout.simple_spinner_item, courseNames)
                adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
                spinner.adapter = adapter
            }
            .addOnFailureListener {
                Toast.makeText(requireContext(), "Error cargando cursos: ${it.message}", Toast.LENGTH_SHORT).show()
            }
    }
}
