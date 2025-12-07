package com.example.edumanager

import android.content.Intent
import android.os.Bundle
import android.widget.ArrayAdapter
import android.widget.AutoCompleteTextView
import android.widget.Button
import android.widget.EditText
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import com.google.firebase.auth.FirebaseAuth
import com.google.firebase.firestore.FirebaseFirestore
import com.google.firebase.database.FirebaseDatabase
import com.google.firebase.Timestamp

class RegistroActivity : AppCompatActivity() {

    private lateinit var etNombre: EditText
    private lateinit var etEmail: EditText
    private lateinit var etPassword: EditText
    private lateinit var spinnerTipoUsuario: AutoCompleteTextView
    private lateinit var btnRegistrar: Button

    private lateinit var auth: FirebaseAuth
    private lateinit var db: FirebaseFirestore
    private lateinit var realtimeDb: FirebaseDatabase

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_registro)

        // 1. Firebase
        auth = FirebaseAuth.getInstance()
        db = FirebaseFirestore.getInstance()
        realtimeDb = FirebaseDatabase.getInstance()

        // 2. Views
        etNombre = findViewById(R.id.etNombre)
        etEmail = findViewById(R.id.etUsuario)   // campo email
        etPassword = findViewById(R.id.etPassword)
        spinnerTipoUsuario = findViewById(R.id.spinnerTipoUsuario)
        btnRegistrar = findViewById(R.id.btnRegistrar)

        // 3. Spinner roles
        val tiposDisplay = arrayOf("Estudiante", "Profesor")
        val adapter = ArrayAdapter(this, android.R.layout.simple_dropdown_item_1line, tiposDisplay)
        spinnerTipoUsuario.setAdapter(adapter)
        spinnerTipoUsuario.setOnClickListener { spinnerTipoUsuario.showDropDown() }

        // 4. Botón registrar
        btnRegistrar.setOnClickListener {
            val nombre = etNombre.text.toString().trim()
            val email = etEmail.text.toString().trim()
            val password = etPassword.text.toString().trim()
            val rolTexto = spinnerTipoUsuario.text.toString().trim()

            val role = when (rolTexto) {
                "Profesor" -> "teacher"
                "Estudiante" -> "student"
                else -> ""
            }

            if (nombre.isEmpty() || email.isEmpty() || password.isEmpty() || role.isEmpty()) {
                Toast.makeText(this, "Completa todos los campos", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }

            if (password.length < 6) {
                Toast.makeText(this, "La contraseña debe tener al menos 6 caracteres", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }

            registerUserWithFirebase(nombre, email, password, role)
        }
    }

    /** Crear usuario en Firebase Auth */
    private fun registerUserWithFirebase(name: String, email: String, password: String, role: String) {
        auth.createUserWithEmailAndPassword(email, password)
            .addOnCompleteListener(this) { task ->
                if (task.isSuccessful) {
                    val firebaseUser = auth.currentUser
                    if (firebaseUser != null) {
                        saveUserRole(firebaseUser.uid, name, email, role)
                    }
                } else {
                    Toast.makeText(this, "Fallo el registro: ${task.exception?.message}", Toast.LENGTH_LONG).show()
                }
            }
    }

    /** Guardar datos del usuario en Firestore y Realtime Database */
    private fun saveUserRole(uid: String, name: String, email: String, role: String) {
        val userMap = hashMapOf(
            "uid" to uid,
            "name" to name,
            "email" to email,
            "role" to role,
            "created_at" to Timestamp.now()
        )

        // Save to Firestore
        db.collection("users").document(uid)
            .set(userMap)
            .addOnSuccessListener {
                // Also save to Realtime Database
                val realtimeUserData = hashMapOf(
                    "uid" to uid,
                    "name" to name,
                    "email" to email,
                    "role" to role,
                    "created_at" to System.currentTimeMillis()
                )
                
                realtimeDb.reference
                    .child("edumanager")
                    .child("users")
                    .child(uid)
                    .setValue(realtimeUserData)
                    .addOnSuccessListener {
                        Toast.makeText(this, "Cuenta creada exitosamente", Toast.LENGTH_LONG).show()

                        auth.signOut()

                        val intent = Intent(this, LoginActivity::class.java)
                        intent.addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_NEW_TASK)
                        startActivity(intent)
                        finish()
                    }
                    .addOnFailureListener { e ->
                        Toast.makeText(this, "Error al sincronizar con Realtime DB: ${e.message}", Toast.LENGTH_LONG).show()
                    }
            }
            .addOnFailureListener { e ->
                Toast.makeText(this, "Error al guardar perfil: ${e.message}", Toast.LENGTH_LONG).show()
                auth.currentUser?.delete()
            }
    }
}
