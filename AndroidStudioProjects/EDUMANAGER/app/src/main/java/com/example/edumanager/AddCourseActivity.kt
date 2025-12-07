package com.example.edumanager

import android.app.Activity
import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.provider.MediaStore
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import com.example.edumanager.databinding.ActivityAddCourseBinding
import com.google.firebase.auth.FirebaseAuth
import com.google.firebase.firestore.FirebaseFirestore
import com.google.firebase.database.FirebaseDatabase
import com.google.firebase.storage.FirebaseStorage
import java.util.UUID

class AddCourseActivity : AppCompatActivity() {

    private lateinit var binding: ActivityAddCourseBinding
    private val auth = FirebaseAuth.getInstance()
    private val db = FirebaseFirestore.getInstance()
    private val realtimeDb = FirebaseDatabase.getInstance()
    private val storage = FirebaseStorage.getInstance()
    private var imageUri: Uri? = null

    private val pickImageLauncher = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
        if (result.resultCode == Activity.RESULT_OK) {
            imageUri = result.data?.data
            binding.ivCourseImage.setImageURI(imageUri)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityAddCourseBinding.inflate(layoutInflater)
        setContentView(binding.root)

        supportActionBar?.title = "Agregar Curso"
        supportActionBar?.setDisplayHomeAsUpEnabled(true)

        binding.btnSelectImage.setOnClickListener {
            val intent = Intent(Intent.ACTION_PICK, MediaStore.Images.Media.EXTERNAL_CONTENT_URI)
            pickImageLauncher.launch(intent)
        }

        binding.btnSaveCourse.setOnClickListener {
            saveCourse()
        }
    }

    private fun saveCourse() {
        val name = binding.etCourseName.text.toString().trim()
        val description = binding.etCourseDescription.text.toString().trim()

        if (name.isEmpty()) {
            Toast.makeText(this, "Ingresa el nombre del curso", Toast.LENGTH_SHORT).show()
            return
        }

        val uid = auth.currentUser?.uid
        if (uid == null) {
            Toast.makeText(this, "Usuario no autenticado", Toast.LENGTH_SHORT).show()
            return
        }

        binding.btnSaveCourse.isEnabled = false
        binding.btnSaveCourse.text = "Guardando..."

        // Upload image first if exists
        if (imageUri != null) {
            val ref = storage.reference.child("course_images/${UUID.randomUUID()}")
            ref.putFile(imageUri!!)
                .addOnSuccessListener {
                    ref.downloadUrl.addOnSuccessListener { uri ->
                        saveCourseToFirestore(uid, name, description, uri.toString())
                    }
                }
                .addOnFailureListener {
                    Toast.makeText(this, "Error subiendo imagen: ${it.message}", Toast.LENGTH_SHORT).show()
                    binding.btnSaveCourse.isEnabled = true
                    binding.btnSaveCourse.text = "Guardar Curso"
                }
        } else {
            saveCourseToFirestore(uid, name, description, null)
        }
    }

    private fun saveCourseToFirestore(userId: String, name: String, description: String, imageUrl: String?) {
        val courseId = db.collection("courses").document().id
        
        // Determine if user is professor or student
        com.example.edumanager.data.FirebaseManager.getUserRole(userId,
            onSuccess = { role ->
                val courseData = if (role == "teacher") {
                    // Professor course
                    hashMapOf(
                        "id" to courseId,
                        "name" to name,
                        "description" to description,
                        "professorId" to userId,
                        "studentId" to "", // Empty for professor courses
                        "imageUrl" to (imageUrl ?: ""),
                        "createdAt" to com.google.firebase.Timestamp.now()
                    )
                } else {
                    // Student course
                    hashMapOf(
                        "id" to courseId,
                        "name" to name,
                        "description" to description,
                        "studentId" to userId,
                        "professorId" to "", // Empty for student-created courses
                        "imageUrl" to (imageUrl ?: ""),
                        "createdAt" to com.google.firebase.Timestamp.now()
                    )
                }

                db.collection("courses").document(courseId)
                    .set(courseData)
                    .addOnSuccessListener {
                        // Also save to Realtime Database
                        val realtimeCourseData = hashMapOf(
                            "id" to courseId,
                            "name" to name,
                            "description" to description,
                            "professorId" to (courseData["professorId"] as String),
                            "studentId" to (courseData["studentId"] as String),
                            "imageUrl" to (imageUrl ?: ""),
                            "createdAt" to System.currentTimeMillis()
                        )
                        
                        realtimeDb.reference
                            .child("edumanager")
                            .child("courses")
                            .child(courseId)
                            .setValue(realtimeCourseData)
                            .addOnSuccessListener {
                                // Award points for creating course
                                com.example.edumanager.utils.GamificationManager.awardPoints(
                                    this,
                                    com.example.edumanager.utils.GamificationManager.POINTS_CREATE_COURSE,
                                    "create_course"
                                )
                                
                                Toast.makeText(this, "Curso guardado exitosamente", Toast.LENGTH_SHORT).show()
                                finish()
                            }
                            .addOnFailureListener {
                                Toast.makeText(this, "Error sincronizando con Realtime DB: ${it.message}", Toast.LENGTH_SHORT).show()
                            }
                    }
                    .addOnFailureListener {
                        Toast.makeText(this, "Error guardando curso: ${it.message}", Toast.LENGTH_SHORT).show()
                        binding.btnSaveCourse.isEnabled = true
                        binding.btnSaveCourse.text = "Guardar Curso"
                    }
            },
            onFailure = {
                Toast.makeText(this, "Error determinando rol: ${it.message}", Toast.LENGTH_SHORT).show()
                binding.btnSaveCourse.isEnabled = true
                binding.btnSaveCourse.text = "Guardar Curso"
            }
        )
    }

    override fun onSupportNavigateUp(): Boolean {
        finish()
        return true
    }
}
