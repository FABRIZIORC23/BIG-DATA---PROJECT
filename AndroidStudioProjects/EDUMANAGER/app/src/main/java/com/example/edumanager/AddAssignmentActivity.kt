package com.example.edumanager

import android.app.DatePickerDialog
import android.app.TimePickerDialog
import android.os.Bundle
import android.view.View
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import com.example.edumanager.databinding.ActivityAddAssignmentBinding
import com.example.edumanager.models.Course
import com.example.edumanager.utils.NotificationHelper
import com.google.firebase.Timestamp
import com.google.firebase.auth.FirebaseAuth
import com.google.firebase.firestore.FirebaseFirestore
import java.text.SimpleDateFormat
import java.util.*

class AddAssignmentActivity : AppCompatActivity() {

    private lateinit var binding: ActivityAddAssignmentBinding
    private val auth = FirebaseAuth.getInstance()
    private val db = FirebaseFirestore.getInstance()
    
    private var selectedCourseId: String = ""
    private var selectedCourseName: String = ""
    private var selectedDate: Date? = null
    private var selectedTime: String = ""
    private var selectedPriority: String = "medium"
    
    private val courses = mutableListOf<Course>()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityAddAssignmentBinding.inflate(layoutInflater)
        setContentView(binding.root)

        supportActionBar?.title = "Agregar Tarea"
        supportActionBar?.setDisplayHomeAsUpEnabled(true)

        setupPrioritySpinner()
        loadCourses()
        setupDatePicker()
        setupTimePicker()
        setupSaveButton()
    }

    private fun loadCourses() {
        val uid = auth.currentUser?.uid ?: return

        binding.progressBar.visibility = View.VISIBLE
        
        db.collection("courses")
            .whereEqualTo("studentId", uid)
            .get()
            .addOnSuccessListener { documents ->
                courses.clear()
                for (doc in documents) {
                    val course = Course(
                        id = doc.getString("id") ?: "",
                        name = doc.getString("name") ?: "",
                        description = doc.getString("description") ?: "",
                        studentId = doc.getString("studentId") ?: ""
                    )
                    courses.add(course)
                }
                
                if (courses.isEmpty()) {
                    Toast.makeText(this, "Primero debes crear un curso", Toast.LENGTH_LONG).show()
                    finish()
                    return@addOnSuccessListener
                }
                
                setupCourseSpinner()
                binding.progressBar.visibility = View.GONE
            }
            .addOnFailureListener {
                Toast.makeText(this, "Error cargando cursos: ${it.message}", Toast.LENGTH_SHORT).show()
                binding.progressBar.visibility = View.GONE
            }
    }

    private fun setupCourseSpinner() {
        val courseNames = courses.map { it.name }
        val adapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, courseNames)
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        binding.spinnerCourse.adapter = adapter

        binding.spinnerCourse.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                selectedCourseId = courses[position].id
                selectedCourseName = courses[position].name
            }
            override fun onNothingSelected(parent: AdapterView<*>?) {}
        }
    }

    private fun setupPrioritySpinner() {
        val priorities = arrayOf("Baja", "Media", "Alta")
        val adapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, priorities)
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        binding.spinnerPriority.adapter = adapter
        binding.spinnerPriority.setSelection(1) // Default: Media

        binding.spinnerPriority.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                selectedPriority = when (position) {
                    0 -> "low"
                    1 -> "medium"
                    2 -> "high"
                    else -> "medium"
                }
            }
            override fun onNothingSelected(parent: AdapterView<*>?) {}
        }
    }

    private fun setupDatePicker() {
        binding.btnSelectDate.setOnClickListener {
            val calendar = Calendar.getInstance()
            
            DatePickerDialog(
                this,
                { _, year, month, day ->
                    calendar.set(year, month, day)
                    selectedDate = calendar.time
                    
                    val sdf = SimpleDateFormat("dd/MM/yyyy", Locale.getDefault())
                    binding.tvSelectedDate.text = sdf.format(selectedDate!!)
                    binding.tvSelectedDate.visibility = View.VISIBLE
                },
                calendar.get(Calendar.YEAR),
                calendar.get(Calendar.MONTH),
                calendar.get(Calendar.DAY_OF_MONTH)
            ).apply {
                datePicker.minDate = System.currentTimeMillis()
            }.show()
        }
    }

    private fun setupTimePicker() {
        binding.btnSelectTime.setOnClickListener {
            val calendar = Calendar.getInstance()
            
            TimePickerDialog(
                this,
                { _, hour, minute ->
                    selectedTime = String.format("%02d:%02d", hour, minute)
                    binding.tvSelectedTime.text = selectedTime
                    binding.tvSelectedTime.visibility = View.VISIBLE
                },
                calendar.get(Calendar.HOUR_OF_DAY),
                calendar.get(Calendar.MINUTE),
                true
            ).show()
        }
    }

    private fun setupSaveButton() {
        binding.btnSaveAssignment.setOnClickListener {
            saveAssignment()
        }
    }

    private fun saveAssignment() {
        val title = binding.etAssignmentTitle.text.toString().trim()
        val description = binding.etAssignmentDescription.text.toString().trim()

        if (title.isEmpty()) {
            Toast.makeText(this, "Ingresa el título de la tarea", Toast.LENGTH_SHORT).show()
            return
        }

        if (selectedCourseId.isEmpty()) {
            Toast.makeText(this, "Selecciona un curso", Toast.LENGTH_SHORT).show()
            return
        }

        if (selectedDate == null) {
            Toast.makeText(this, "Selecciona una fecha de vencimiento", Toast.LENGTH_SHORT).show()
            return
        }

        if (selectedTime.isEmpty()) {
            Toast.makeText(this, "Selecciona una hora de vencimiento", Toast.LENGTH_SHORT).show()
            return
        }

        val uid = auth.currentUser?.uid ?: return

        binding.btnSaveAssignment.isEnabled = false
        binding.btnSaveAssignment.text = "Guardando..."

        val assignmentId = db.collection("assignments").document().id
        
        val assignmentData = hashMapOf(
            "id" to assignmentId,
            "title" to title,
            "description" to description,
            "courseId" to selectedCourseId,
            "courseName" to selectedCourseName,
            "studentId" to uid,
            "dueDate" to Timestamp(selectedDate!!),
            "dueTime" to selectedTime,
            "priority" to selectedPriority,
            "submitted" to false,
            "notificationScheduled" to false,
            "createdAt" to Timestamp.now()
        )

        db.collection("assignments").document(assignmentId)
            .set(assignmentData)
            .addOnSuccessListener {
                // Schedule notification
                NotificationHelper.scheduleAssignmentNotification(
                    this,
                    assignmentId,
                    title,
                    selectedDate!!,
                    selectedTime
                )
                
                // Award points for creating assignment
                com.example.edumanager.utils.GamificationManager.awardPoints(
                    this,
                    com.example.edumanager.utils.GamificationManager.POINTS_CREATE_ASSIGNMENT,
                    "create_assignment"
                )
                
                Toast.makeText(this, "Tarea guardada exitosamente", Toast.LENGTH_SHORT).show()
                finish()
            }
            .addOnFailureListener {
                Toast.makeText(this, "Error guardando tarea: ${it.message}", Toast.LENGTH_SHORT).show()
                binding.btnSaveAssignment.isEnabled = true
                binding.btnSaveAssignment.text = "Guardar Tarea"
            }
    }

    override fun onSupportNavigateUp(): Boolean {
        finish()
        return true
    }
}
