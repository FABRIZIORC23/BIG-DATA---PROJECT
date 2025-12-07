package com.example.edumanager.fragments

import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.ArrayAdapter
import android.widget.ListView
import android.widget.Toast
import androidx.fragment.app.Fragment
import com.example.edumanager.R
import org.json.JSONArray

class UniversitiesFragment : Fragment() {

    override fun onCreateView(
        inflater: LayoutInflater, container: ViewGroup?,
        savedInstanceState: Bundle?
    ): View? {
        val view = inflater.inflate(R.layout.fragment_universities, container, false)
        val listView = view.findViewById<ListView>(R.id.listViewUniversities)

        try {
            val json = requireContext().assets.open("universidades.json").bufferedReader().use { it.readText() }
            val jsonArray = JSONArray(json)
            val universities = mutableListOf<String>()

            for (i in 0 until jsonArray.length()) {
                val uni = jsonArray.getJSONObject(i)
                universities.add(uni.getString("nombre"))
            }

            val adapter = ArrayAdapter(requireContext(), android.R.layout.simple_list_item_1, universities)
            listView.adapter = adapter

        } catch (e: Exception) {
            Toast.makeText(context, "Error cargando universidades", Toast.LENGTH_SHORT).show()
        }

        return view
    }
}
