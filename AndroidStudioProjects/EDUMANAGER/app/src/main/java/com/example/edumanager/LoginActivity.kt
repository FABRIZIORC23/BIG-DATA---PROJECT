package com.example.edumanager

import android.content.Intent
import android.os.Bundle
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import com.example.edumanager.databinding.ActivityLoginBinding
import com.google.firebase.auth.FirebaseAuth
import com.google.firebase.firestore.FirebaseFirestore

class LoginActivity : AppCompatActivity() {

    private lateinit var binding: ActivityLoginBinding
    private val auth = FirebaseAuth.getInstance()
    private val db = FirebaseFirestore.getInstance()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityLoginBinding.inflate(layoutInflater)
        setContentView(binding.root)

        // ⭐ 1. SI YA ESTÁ LOGUEADO → PASAR DIRECTO
        auth.currentUser?.let { user ->
            verificarPerfil(user.uid)
            return
        }

        // ⭐ 2. LOGIN MANUAL
        binding.btnLogin.setOnClickListener {
            val email = binding.etUser.text.toString().trim()
            val password = binding.etPass.text.toString().trim()

            if (email.isEmpty() || password.isEmpty()) {
                Toast.makeText(this, "Complete todos los campos", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }

            auth.signInWithEmailAndPassword(email, password)
                .addOnSuccessListener {
                    val uid = auth.currentUser!!.uid
                    verificarPerfil(uid)
                }
                .addOnFailureListener {
                    Toast.makeText(this, "Credenciales incorrectas", Toast.LENGTH_SHORT).show()
                }
        }

        // ⭐ 3. BOTÓN: IR A REGISTRO
        binding.tvRegister.setOnClickListener {
            startActivity(Intent(this, RegistroActivity::class.java))
        }
    }

    // -------------------------------------------------------------------
    // ⭐ VERIFICAR PERFIL (primera vez vs dashboard)
    // -------------------------------------------------------------------
    private fun verificarPerfil(uid: String) {
        db.collection("users").document(uid)
            .get()
            .addOnSuccessListener { doc ->

                // Si NO existe el perfil → crear
                if (!doc.exists() || doc.getBoolean("perfilCompleto") != true) {
                    startActivity(Intent(this, SetupPerfilActivity::class.java))
                    finish()
                    return@addOnSuccessListener
                }

                // Si ya tiene perfil → ir al rol correcto
                val role = doc.getString("role")

                if (role == "teacher") {
                    startActivity(Intent(this, DashboardProfesorActivity::class.java))
                } else {
                    startActivity(Intent(this, DashboardEstudianteActivity::class.java))
                }

                finish()
            }
            .addOnFailureListener {
                Toast.makeText(this, "Error obteniendo datos del usuario", Toast.LENGTH_SHORT).show()
            }
    }
}
