package com.example.edumanager.data

import android.net.Uri
import com.google.firebase.auth.FirebaseAuth
import com.google.firebase.database.FirebaseDatabase
import com.google.firebase.firestore.FirebaseFirestore
import com.google.firebase.storage.FirebaseStorage
import java.util.UUID

object FirebaseManager {

    private val auth: FirebaseAuth = FirebaseAuth.getInstance()
    private val db: FirebaseFirestore = FirebaseFirestore.getInstance()
    private val realtimeDb: FirebaseDatabase = FirebaseDatabase.getInstance()
    private val storage: FirebaseStorage = FirebaseStorage.getInstance()

    // Auth
    fun getCurrentUser() = auth.currentUser
    fun signOut() = auth.signOut()

    // Firestore (Users, Roles)
    fun getUserRole(uid: String, onSuccess: (String?) -> Unit, onFailure: (Exception) -> Unit) {
        db.collection("users").document(uid).get()
            .addOnSuccessListener { document ->
                onSuccess(document.getString("role"))
            }
            .addOnFailureListener { onFailure(it) }
    }

    // Firestore Courses for Professor
    fun getCoursesForProfessor(
        onSuccess: (List<Map<String, Any>>) -> Unit,
        onFailure: (Exception) -> Unit
    ) {
        val uid = auth.currentUser?.uid
        if (uid == null) {
            onFailure(Exception("Usuario no autenticado"))
            return
        }

        db.collection("courses")
            .whereEqualTo("professorId", uid)
            .get()
            .addOnSuccessListener { documents ->
                val courses = documents.map { doc ->
                    mapOf(
                        "id" to (doc.getString("id") ?: ""),
                        "name" to (doc.getString("name") ?: ""),
                        "description" to (doc.getString("description") ?: ""),
                        "professorId" to (doc.getString("professorId") ?: ""),
                        "studentId" to (doc.getString("studentId") ?: ""),
                        "imageUrl" to (doc.getString("imageUrl") ?: "")
                    )
                }
                onSuccess(courses)
            }
            .addOnFailureListener { exception ->
                onFailure(exception)
            }
    }

    // Firestore (Users)
    fun getStudents(onSuccess: (List<Map<String, Any>>) -> Unit, onFailure: (Exception) -> Unit) {
        db.collection("users").whereEqualTo("role", "student")
            .get()
            .addOnSuccessListener { snapshot ->
                val students = snapshot.documents.map { it.data ?: emptyMap() }
                onSuccess(students)
            }
            .addOnFailureListener { onFailure(it) }
    }

    // Storage (Images)
    fun uploadImage(imageUri: Uri, folder: String = "images", onSuccess: (String) -> Unit, onFailure: (Exception) -> Unit) {
        val ref = storage.reference.child("$folder/${UUID.randomUUID()}")
        ref.putFile(imageUri)
            .addOnSuccessListener {
                ref.downloadUrl.addOnSuccessListener { uri ->
                    onSuccess(uri.toString())
                }
            }
            .addOnFailureListener { onFailure(it) }
    }
}
