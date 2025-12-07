package com.example.edumanager

import android.os.Bundle
import android.widget.ArrayAdapter
import android.widget.AutoCompleteTextView
import android.widget.Button
import android.widget.EditText
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import com.google.firebase.firestore.FirebaseFirestore
import com.google.firebase.Timestamp
import org.json.JSONArray

class HorarioUniversidadActivityProf : AppCompatActivity() {

    private lateinit var spinnerUniversidades: AutoCompleteTextView
    private lateinit var spinnerHorario: AutoCompleteTextView
    private lateinit var etNombreCurso: EditText
    private lateinit var btnCrearCurso: Button

    private lateinit var db: FirebaseFirestore

    // Mapea nombre → id (del archivo JSON)
    private var universidadesMap = mutableMapOf<String, String>()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_horario_universidad_prof)

        db = FirebaseFirestore.getInstance()

        spinnerUniversidades = findViewById(R.id.spinnerUniversidades)
        spinnerHorario = findViewById(R.id.spinnerHorario)
        etNombreCurso = findViewById(R.id.etNombreCurso)
        btnCrearCurso = findViewById(R.id.btnCrearCurso)

        cargarUniversidadesDesdeJSON()
        cargarHorarios()

        btnCrearCurso.setOnClickListener {
            crearCurso()
        }
    }

    // ---------------------------------------------------
    // 1️⃣ CARGAR UNIVERSIDADES DESDE assets/universidades.json
    // ---------------------------------------------------
    private fun cargarUniversidadesDesdeJSON() {
        try {
            val inputStream = assets.open("universidades.json")
            val jsonString = inputStream.bufferedReader().use { it.readText() }
            val jsonArray = JSONArray(jsonString)

            val nombresList = mutableListOf<String>()
            universidadesMap.clear()

            for (i in 0 until jsonArray.length()) {
                val item = jsonArray.getJSONObject(i)
                val nombre = item.getString("nombre")
                val id = item.getString("abreviatura")  // ← AQUÍ EL CAMBIO

                nombresList.add(nombre)
                universidadesMap[nombre] = id
            }

            val adapter = ArrayAdapter(
                this,
                android.R.layout.simple_dropdown_item_1line,
                nombresList
            )

            spinnerUniversidades.setAdapter(adapter)
            spinnerUniversidades.setOnClickListener { spinnerUniversidades.showDropDown() }

        } catch (e: Exception) {
            Toast.makeText(this, "Error leyendo universidades.json", Toast.LENGTH_SHORT).show()
            e.printStackTrace()
        }
    }

    // ---------------------------------------------------
    // 2️⃣ HORARIOS (luego se hará dinámico)
    // ---------------------------------------------------
    private fun cargarHorarios() {
        val horarios = listOf(
            "Lunes - 8:00 a.m.",
            "Lunes - 10:00 a.m.",
            "Martes - 2:00 p.m.",
            "Miércoles - 11:00 a.m.",
            "Jueves - 3:00 p.m.",
            "Viernes - 9:00 a.m."
        )

        val adapter = ArrayAdapter(this, android.R.layout.simple_dropdown_item_1line, horarios)
        spinnerHorario.setAdapter(adapter)
        spinnerHorario.setOnClickListener { spinnerHorario.showDropDown() }
    }

    // ---------------------------------------------------
    // 3️⃣ CREAR CURSO EN FIRESTORE
    // ---------------------------------------------------
    private fun crearCurso() {
        val universidadNombre = spinnerUniversidades.text.toString()
        val nombreCurso = etNombreCurso.text.toString()
        val horario = spinnerHorario.text.toString()

        if (universidadNombre.isEmpty() || nombreCurso.isEmpty() || horario.isEmpty()) {
            Toast.makeText(this, "Completa todos los campos", Toast.LENGTH_SHORT).show()
            return
        }

        val universidadId = universidadesMap[universidadNombre] ?: return

        val curso = hashMapOf(
            "nombre" to nombreCurso,
            "universidadId" to universidadId,
            "horario" to horario,
            "semanas" to 16,
            "created_at" to Timestamp.now()
        )

        db.collection("cursos")
            .add(curso)
            .addOnSuccessListener { docRef ->
                generarSemanas(docRef.id)
            }
            .addOnFailureListener {
                Toast.makeText(this, "Error al crear curso", Toast.LENGTH_LONG).show()
            }
    }

    // ---------------------------------------------------
    // 4️⃣ GENERAR 16 SEMANAS AUTOMÁTICAMENTE EN FIRESTORE
    // ---------------------------------------------------
    private fun generarSemanas(cursoId: String) {
        val batch = db.batch()

        for (semana in 1..16) {
            val ref = db.collection("asistencias_semana").document()
            val data = hashMapOf(
                "cursoId" to cursoId,
                "semana" to semana,
                "estado" to "pendiente"
            )
            batch.set(ref, data)
        }

        batch.commit()
            .addOnSuccessListener {
                Toast.makeText(this, "Curso y semanas creados correctamente", Toast.LENGTH_LONG).show()
            }
            .addOnFailureListener {
                Toast.makeText(this, "Error creando semanas", Toast.LENGTH_LONG).show()
            }
    }
}
