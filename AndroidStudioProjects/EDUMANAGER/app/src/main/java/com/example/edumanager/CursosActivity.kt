package com.example.edumanager

import android.os.Bundle
import androidx.appcompat.app.AppCompatActivity
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView

class CursosActivity : AppCompatActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_cursos)

        val recycler = findViewById<RecyclerView>(R.id.recyclerCursos)
        recycler.layoutManager = LinearLayoutManager(this)

        val cursos = listOf("Matemática I", "Programación", "Inglés Técnico", "Estadística")
        recycler.adapter = CursoAdapter(cursos)
    }
}
