// Ejecutar una sola vez para cargar TODAS las universidades
package com.example.edumanager

import android.os.Bundle
import androidx.appcompat.app.AppCompatActivity
import com.google.firebase.firestore.FirebaseFirestore
import org.json.JSONArray
import java.io.InputStream

class CargarUniversidadesActivity : AppCompatActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val db = FirebaseFirestore.getInstance()

        val inputStream: InputStream = assets.open("universidades.json")
        val json = inputStream.bufferedReader().use { it.readText() }

        val array = JSONArray(json)

        for (i in 0 until array.length()) {
            val item = array.getJSONObject(i)

            val data = hashMapOf(
                "nombre" to item.getString("nombre"),
                "abreviatura" to item.getString("abreviatura"),
                "tipo" to item.getString("tipo")
            )

            db.collection("universidades").add(data)
        }

        finish()
    }
}
