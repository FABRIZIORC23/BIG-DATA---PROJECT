package com.example.edumanager

import android.app.TimePickerDialog
import android.graphics.Color
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.view.View
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.ImageView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import com.example.edumanager.databinding.ActivityAddScheduleBinding
import com.example.edumanager.models.Course
import com.example.edumanager.models.Schedule
import com.google.firebase.Timestamp
import com.google.firebase.auth.FirebaseAuth
import com.google.firebase.firestore.FirebaseFirestore
import com.google.firebase.database.FirebaseDatabase
import java.util.*

class AddScheduleActivity : AppCompatActivity() {

    private lateinit var binding: ActivityAddScheduleBinding
    private val auth = FirebaseAuth.getInstance()
    private val db = FirebaseFirestore.getInstance()
    private val realtimeDb = FirebaseDatabase.getInstance()
    
    private var selectedCourseId: String = ""
    private var selectedCourseName: String = ""
    private var selectedDay: String = ""
    private var selectedStartTime: String = ""
    private var selectedEndTime: String = ""
    private var selectedColor: String = Schedule.COURSE_COLORS[0]
    
    private val courses = mutableListOf<Course>()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityAddScheduleBinding.inflate(layoutInflater)
        setContentView(binding.root)

        supportActionBar?.title = "Agregar Horario"
        supportActionBar?.setDisplayHomeAsUpEnabled(true)

        setupDaySpinner()
        setupColorPicker()
        loadCourses()
        setupTimePickers()
        setupSaveButton()
    }

    private fun loadCourses() {
        val uid = auth.currentUser?.uid ?: return

        binding.progressBar.visibility = View.VISIBLE
        
        db.collection("courses")
            .whereEqualTo("professorId", uid)
            .get()
            .addOnSuccessListener { documents ->
                courses.clear()
                for (doc in documents) {
                    val course = Course(
                        id = doc.getString("id") ?: "",
                        name = doc.getString("name") ?: "",
                        description = doc.getString("description") ?: "",
                        professorId = doc.getString("professorId") ?: ""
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

    private fun setupDaySpinner() {
        val adapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, Schedule.DAYS_OF_WEEK)
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        binding.spinnerDay.adapter = adapter

        binding.spinnerDay.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                selectedDay = Schedule.DAYS_OF_WEEK[position]
            }
            override fun onNothingSelected(parent: AdapterView<*>?) {}
        }
    }

    private fun setupColorPicker() {
        for (color in Schedule.COURSE_COLORS) {
            val colorView = ImageView(this)
            val size = (48 * resources.displayMetrics.density).toInt()
            val margin = (8 * resources.displayMetrics.density).toInt()
            
            val params = android.widget.LinearLayout.LayoutParams(size, size)
            params.setMargins(margin, 0, margin, 0)
            colorView.layoutParams = params
            
            val drawable = GradientDrawable()
            drawable.shape = GradientDrawable.OVAL
            drawable.setColor(Color.parseColor(color))
            colorView.setImageDrawable(drawable)
            
            colorView.setOnClickListener {
                selectedColor = color
                updateColorSelection()
            }
            
            binding.colorPicker.addView(colorView)
        }
        updateColorSelection()
    }

    private fun updateColorSelection() {
        for (i in 0 until binding.colorPicker.childCount) {
            val colorView = binding.colorPicker.getChildAt(i) as ImageView
            val color = Schedule.COURSE_COLORS[i]
            
            val drawable = GradientDrawable()
            drawable.shape = GradientDrawable.OVAL
            drawable.setColor(Color.parseColor(color))
            
            if (color == selectedColor) {
                drawable.setStroke(6, Color.BLACK)
            }
            
            colorView.setImageDrawable(drawable)
        }
    }

    private fun setupTimePickers() {
        binding.btnSelectStartTime.setOnClickListener {
            val calendar = Calendar.getInstance()
            
            TimePickerDialog(
                this,
                { _, hour, minute ->
                    selectedStartTime = String.format("%02d:%02d", hour, minute)
                    binding.tvStartTime.text = "Hora: $selectedStartTime"
                    binding.tvStartTime.visibility = View.VISIBLE
                },
                calendar.get(Calendar.HOUR_OF_DAY),
                calendar.get(Calendar.MINUTE),
                true
            ).show()
        }

        binding.btnSelectEndTime.setOnClickListener {
            val calendar = Calendar.getInstance()
            
            TimePickerDialog(
                this,
                { _, hour, minute ->
                    selectedEndTime = String.format("%02d:%02d", hour, minute)
                    binding.tvEndTime.text = "Hora: $selectedEndTime"
                    binding.tvEndTime.visibility = View.VISIBLE
                },
                calendar.get(Calendar.HOUR_OF_DAY),
                calendar.get(Calendar.MINUTE),
                true
            ).show()
        }
    }

    private fun setupSaveButton() {
        binding.btnSaveSchedule.setOnClickListener {
            saveSchedule()
        }
    }

    private fun saveSchedule() {
        val classroom = binding.etClassroom.text.toString().trim()

        if (selectedCourseId.isEmpty()) {
            Toast.makeText(this, "Selecciona un curso", Toast.LENGTH_SHORT).show()
            return
        }

        if (selectedDay.isEmpty()) {
            Toast.makeText(this, "Selecciona un día", Toast.LENGTH_SHORT).show()
            return
        }

        if (selectedStartTime.isEmpty()) {
            Toast.makeText(this, "Selecciona hora de inicio", Toast.LENGTH_SHORT).show()
            return
        }

        if (selectedEndTime.isEmpty()) {
            Toast.makeText(this, "Selecciona hora de fin", Toast.LENGTH_SHORT).show()
            return
        }

        if (classroom.isEmpty()) {
            Toast.makeText(this, "Ingresa el aula/salón", Toast.LENGTH_SHORT).show()
            return
        }

        val uid = auth.currentUser?.uid ?: return

        binding.btnSaveSchedule.isEnabled = false
        binding.btnSaveSchedule.text = "Guardando..."

        val scheduleId = db.collection("schedules").document().id
        
        val scheduleData = hashMapOf(
            "id" to scheduleId,
            "professorId" to uid,
            "courseId" to selectedCourseId,
            "courseName" to selectedCourseName,
            "dayOfWeek" to selectedDay,
            "startTime" to selectedStartTime,
            "endTime" to selectedEndTime,
            "classroom" to classroom,
            "color" to selectedColor,
            "createdAt" to Timestamp.now()
        )

        db.collection("schedules").document(scheduleId)
            .set(scheduleData)
            .addOnSuccessListener {
                // Also save to Realtime Database
                val realtimeScheduleData = hashMapOf(
                    "id" to scheduleId,
                    "professorId" to uid,
                    "courseId" to selectedCourseId,
                    "courseName" to selectedCourseName,
                    "dayOfWeek" to selectedDay,
                    "startTime" to selectedStartTime,
                    "endTime" to selectedEndTime,
                    "classroom" to classroom,
                    "color" to selectedColor,
                    "createdAt" to System.currentTimeMillis()
                )
                
                realtimeDb.reference
                    .child("edumanager")
                    .child("schedules")
                    .child(scheduleId)
                    .setValue(realtimeScheduleData)
                    .addOnSuccessListener {
                        Toast.makeText(this, "Horario guardado exitosamente", Toast.LENGTH_SHORT).show()
                        finish()
                    }
                    .addOnFailureListener {
                        Toast.makeText(this, "Error sincronizando con Realtime DB: ${it.message}", Toast.LENGTH_SHORT).show()
                    }
            }
            .addOnFailureListener {
                Toast.makeText(this, "Error guardando horario: ${it.message}", Toast.LENGTH_SHORT).show()
                binding.btnSaveSchedule.isEnabled = true
                binding.btnSaveSchedule.text = "Guardar Horario"
            }
    }

    override fun onSupportNavigateUp(): Boolean {
        finish()
        return true
    }
}
