package com.example.edumanager

import android.app.Activity
import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.provider.MediaStore
import android.view.Menu
import android.view.MenuItem
import android.view.View
import android.widget.ArrayAdapter
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import com.example.edumanager.databinding.ActivitySetupPerfilBinding
import com.google.android.gms.maps.CameraUpdateFactory
import com.google.android.gms.maps.GoogleMap
import com.google.android.gms.maps.OnMapReadyCallback
import com.google.android.gms.maps.SupportMapFragment
import com.google.android.gms.maps.model.LatLng
import com.google.android.gms.maps.model.MarkerOptions
import com.google.firebase.auth.FirebaseAuth
import com.google.firebase.firestore.FirebaseFirestore
import com.google.firebase.firestore.SetOptions
import com.google.firebase.storage.FirebaseStorage
import org.json.JSONArray
import java.util.UUID

class SetupPerfilActivity : AppCompatActivity(), OnMapReadyCallback {

    private lateinit var binding: ActivitySetupPerfilBinding
    private val auth = FirebaseAuth.getInstance()
    private val db = FirebaseFirestore.getInstance()
    private val storage = FirebaseStorage.getInstance()

    private val universidadesMap = mutableMapOf<String, String>() // nombre → abreviatura
    private var googleMap: GoogleMap? = null
    private var selectedLocation: LatLng? = null
    private var imageUri: Uri? = null

    private val pickImageLauncher = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
        if (result.resultCode == Activity.RESULT_OK) {
            imageUri = result.data?.data
            binding.ivProfile.setImageURI(imageUri)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivitySetupPerfilBinding.inflate(layoutInflater)
        setContentView(binding.root)

        // Setup Toolbar if needed, or rely on default action bar
        supportActionBar?.title = "Configurar Perfil"

        cargarUniversidades()
        cargarSpinnersBase()
        cargarInfoUsuario()

        // Map Setup
        val mapFragment = supportFragmentManager.findFragmentById(R.id.mapContainer) as SupportMapFragment
        mapFragment.getMapAsync(this)

        // Photo Upload
        binding.btnUploadPhoto.setOnClickListener {
            val intent = Intent(Intent.ACTION_PICK, MediaStore.Images.Media.EXTERNAL_CONTENT_URI)
            pickImageLauncher.launch(intent)
        }

        binding.btnGuardarPerfil.setOnClickListener { guardarPerfil() }
    }

    override fun onCreateOptionsMenu(menu: Menu?): Boolean {
        menuInflater.inflate(R.menu.student_bottom_menu, menu) // Reusing a menu resource for simplicity or create a new one
        return true
    }

    override fun onOptionsItemSelected(item: MenuItem): Boolean {
        return when (item.itemId) {
            R.id.nav_profile -> {
                Toast.makeText(this, "Ya estás en el perfil", Toast.LENGTH_SHORT).show()
                true
            }
            else -> super.onOptionsItemSelected(item)
        }
    }

    override fun onMapReady(map: GoogleMap) {
        googleMap = map
        val defaultLocation = LatLng(-12.0464, -77.0428) // Lima, Peru
        googleMap?.moveCamera(CameraUpdateFactory.newLatLngZoom(defaultLocation, 10f))

        googleMap?.setOnMapClickListener { latLng ->
            googleMap?.clear()
            googleMap?.addMarker(MarkerOptions().position(latLng).title("Ubicación seleccionada"))
            selectedLocation = latLng
        }
    }

    // --------------------------------------------------------------------
    // 1. Cargar lista de universidades desde /assets
    // --------------------------------------------------------------------
    private fun cargarUniversidades() {
        try {
            val json = assets.open("universidades.json").bufferedReader().use { it.readText() }
            val jsonArray = JSONArray(json)

            val nombres = mutableListOf<String>()
            universidadesMap.clear()

            for (i in 0 until jsonArray.length()) {
                val uni = jsonArray.getJSONObject(i)
                val nombre = uni.getString("nombre")
                val abreviatura = uni.getString("abreviatura")

                nombres.add(nombre)
                universidadesMap[nombre] = abreviatura
            }

            val adapter = ArrayAdapter(
                this,
                android.R.layout.simple_dropdown_item_1line,
                nombres
            )

            binding.spinnerUniversidad.setAdapter(adapter)
            binding.spinnerUniversidad.setOnClickListener {
                binding.spinnerUniversidad.showDropDown()
            }


        } catch (e: Exception) {
            Toast.makeText(
                this,
                "Error leyendo universidades.json: ${e.message}",
                Toast.LENGTH_LONG
            ).show()
        }
    }

    // --------------------------------------------------------------------
    // 2. Adaptadores de campos base
    // --------------------------------------------------------------------
    private fun cargarSpinnersBase() {
        val cargas = listOf("Tiempo completo", "Medio tiempo", "Por horas")
        binding.spinnerCarga.setAdapter(
            ArrayAdapter(this, android.R.layout.simple_dropdown_item_1line, cargas)
        )
    }

    // --------------------------------------------------------------------
    // 3. Leer información del usuario + rol real desde Firebase
    // --------------------------------------------------------------------
    private fun cargarInfoUsuario() {
        val uid = auth.currentUser?.uid ?: return
        val userEmail = auth.currentUser?.email ?: ""

        db.collection("users").document(uid)
            .get()
            .addOnSuccessListener { doc ->

                // Si el documento NO existe, crearlo con información básica
                if (!doc.exists()) {
                    Toast.makeText(this, "Creando tu perfil...", Toast.LENGTH_SHORT).show()
                    
                    // Crear documento básico - el usuario deberá seleccionar su rol manualmente
                    val basicUserData = hashMapOf(
                        "uid" to uid,
                        "email" to userEmail,
                        "role" to "student", // Por defecto estudiante, puede cambiarse
                        "perfilCompleto" to false
                    )
                    
                    db.collection("users").document(uid)
                        .set(basicUserData)
                        .addOnSuccessListener {
                            // Mostrar campos de estudiante por defecto
                            mostrarCamposEstudiante()
                            Toast.makeText(this, "Perfil creado. Completa tu información.", Toast.LENGTH_SHORT).show()
                        }
                        .addOnFailureListener {
                            Toast.makeText(this, "Error creando perfil: ${it.message}", Toast.LENGTH_LONG).show()
                        }
                    return@addOnSuccessListener
                }

                // CAMPO CORRECTO: "role"
                val role = doc.getString("role")

                if (role == null) {
                    Toast.makeText(this, "No se encontró tu rol. Por favor, vuelve a registrarte.", Toast.LENGTH_LONG).show()
                    // Cerrar sesión y volver al login
                    auth.signOut()
                    startActivity(Intent(this, LoginActivity::class.java))
                    finish()
                    return@addOnSuccessListener
                }

                // Mostrar campos según el rol almacenado en Firebase
                when (role) {
                    "teacher" -> mostrarCamposProfesor()
                    "student" -> mostrarCamposEstudiante()
                    else -> {
                        Toast.makeText(this, "Rol desconocido: $role", Toast.LENGTH_SHORT).show()
                        mostrarCamposEstudiante() // Por defecto
                    }
                }

                // Pre-cargar si existen
                doc.getString("universidadNombre")?.let {
                    binding.spinnerUniversidad.setText(it, false)
                }
                doc.getString("carga")?.let {
                    binding.spinnerCarga.setText(it, false)
                }
                doc.getString("cursos")?.let {
                    binding.etCursosProfesor.setText(it)
                }
                doc.getString("carrera")?.let {
                    binding.etCarrera.setText(it)
                }
                doc.getString("ciclo")?.let {
                    binding.etCiclo.setText(it)
                }
                
                // Load location if exists (simplified)
                val lat = doc.getDouble("locationLat")
                val lng = doc.getDouble("locationLng")
                if (lat != null && lng != null) {
                    val loc = LatLng(lat, lng)
                    selectedLocation = loc
                    // Map might not be ready yet, so we'd need to handle that, but for now let's assume user picks again or we just save
                }
            }
            .addOnFailureListener {
                Toast.makeText(this, "Error cargando tus datos: ${it.message}", Toast.LENGTH_LONG).show()
            }
    }

    // --------------------------------------------------------------------
    // 4. Mostrar campos según rol
    // --------------------------------------------------------------------
    private fun mostrarCamposProfesor() {
        binding.apply {
            spinnerCarga.visibility = View.VISIBLE
            etCursosProfesor.visibility = View.VISIBLE
            etCarrera.visibility = View.GONE
            etCiclo.visibility = View.GONE
        }
    }

    private fun mostrarCamposEstudiante() {
        binding.apply {
            spinnerCarga.visibility = View.GONE
            etCursosProfesor.visibility = View.GONE
            etCarrera.visibility = View.VISIBLE
            etCiclo.visibility = View.VISIBLE
        }
    }

    // --------------------------------------------------------------------
    // 5. Guardar perfil en Firestore
    // --------------------------------------------------------------------
    private fun guardarPerfil() {
        val uid = auth.currentUser?.uid ?: return

        val universidadNombre = binding.spinnerUniversidad.text.toString()
        val universidadId = universidadesMap[universidadNombre]

        if (universidadId.isNullOrEmpty()) {
            Toast.makeText(this, "Selecciona una universidad", Toast.LENGTH_SHORT).show()
            return
        }

        // Upload image first if exists
        if (imageUri != null) {
            val ref = storage.reference.child("profile_images/$uid/${UUID.randomUUID()}")
            ref.putFile(imageUri!!)
                .addOnSuccessListener { taskSnapshot ->
                    ref.downloadUrl.addOnSuccessListener { uri ->
                        saveFirestoreData(uid, universidadId, universidadNombre, uri.toString())
                    }
                }
                .addOnFailureListener {
                    Toast.makeText(this, "Error subiendo imagen", Toast.LENGTH_SHORT).show()
                    saveFirestoreData(uid, universidadId, universidadNombre, null)
                }
        } else {
            saveFirestoreData(uid, universidadId, universidadNombre, null)
        }
    }

    private fun saveFirestoreData(uid: String, universidadId: String, universidadNombre: String, photoUrl: String?) {
        db.collection("users").document(uid).get().addOnSuccessListener { doc ->
            val role = doc.getString("role") ?: return@addOnSuccessListener

            val data = hashMapOf<String, Any>(
                "perfilCompleto" to true,
                "universidadId" to universidadId,
                "universidadNombre" to universidadNombre
            )
            
            if (photoUrl != null) {
                data["photoUrl"] = photoUrl
            }
            
            if (selectedLocation != null) {
                data["locationLat"] = selectedLocation!!.latitude
                data["locationLng"] = selectedLocation!!.longitude
            }

            if (role == "teacher") {
                data["carga"] = binding.spinnerCarga.text.toString().trim()
                data["cursos"] = binding.etCursosProfesor.text.toString().trim()
            } else if (role == "student") {
                data["carrera"] = binding.etCarrera.text.toString().trim()
                data["ciclo"] = binding.etCiclo.text.toString().trim()
            }

            db.collection("users").document(uid)
                .set(data, SetOptions.merge())
                .addOnSuccessListener {
                    Toast.makeText(this, "Perfil guardado correctamente", Toast.LENGTH_SHORT).show()
                    
                    if (role == "teacher") {
                        startActivity(Intent(this@SetupPerfilActivity, DashboardProfesorActivity::class.java))
                    } else {
                        startActivity(Intent(this@SetupPerfilActivity, DashboardEstudianteActivity::class.java))
                    }
                    finish()
                }
                .addOnFailureListener {
                    Toast.makeText(this, "Error guardando perfil", Toast.LENGTH_SHORT).show()
                }
        }
    }
}
