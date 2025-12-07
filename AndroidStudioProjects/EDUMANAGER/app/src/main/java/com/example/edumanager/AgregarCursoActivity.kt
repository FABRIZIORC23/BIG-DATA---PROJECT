package com.example.edumanager

import android.os.Bundle
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import com.google.android.material.textfield.TextInputEditText
import com.google.android.material.button.MaterialButton

class AgregarCursoActivity : AppCompatActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_agregar_curso)

        val etNombre = findViewById<TextInputEditText>(R.id.etNombreCurso)
        val etCodigo = findViewById<TextInputEditText>(R.id.etCodigoCurso)
        val btnGuardar = findViewById<MaterialButton>(R.id.btnGuardarCurso)

        btnGuardar.setOnClickListener {
            val nombre = etNombre.text.toString()
            val codigo = etCodigo.text.toString()

            if (nombre.isNotEmpty() && codigo.isNotEmpty()) {
                Toast.makeText(this, "Curso '$nombre' agregado exitosamente", Toast.LENGTH_SHORT).show()
                finish()
            } else {
                Toast.makeText(this, "Completa todos los campos", Toast.LENGTH_SHORT).show()
            }
        }
    }
}
