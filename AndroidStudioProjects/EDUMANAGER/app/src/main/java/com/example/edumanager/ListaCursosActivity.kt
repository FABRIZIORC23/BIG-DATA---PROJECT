package com.example.edumanager

import android.os.Bundle
import androidx.appcompat.app.AppCompatActivity
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView

class ListaCursosActivity : AppCompatActivity() {

    private lateinit var recyclerCursos: RecyclerView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_lista_cursos)

        recyclerCursos = findViewById(R.id.recyclerCursos)

        // Configurar RecyclerView
        recyclerCursos.layoutManager = LinearLayoutManager(this)

        // Datos de ejemplo
        val cursos = listOf("Matemática", "Física", "Programación", "Estadística")

        // Adaptador
        recyclerCursos.adapter = CursoAdapter(cursos)
    }
}
