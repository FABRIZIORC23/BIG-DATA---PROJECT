package com.example.edumanager.models

data class Achievement(
    val id: String = "",
    val name: String = "",
    val description: String = "",
    val iconName: String = "", // trophy, star, medal, etc.
    val pointsRequired: Int = 0,
    val category: String = "", // tasks, courses, streaks, social
    val unlocked: Boolean = false,
    val unlockedAt: Long = 0L
) {
    companion object {
        fun getAllAchievements(): List<Achievement> {
            return listOf(
                Achievement(
                    id = "first_course",
                    name = "Primer Paso",
                    description = "Crea tu primer curso",
                    iconName = "trophy",
                    pointsRequired = 50,
                    category = "courses"
                ),
                Achievement(
                    id = "organizer",
                    name = "Organizador",
                    description = "Crea 5 cursos",
                    iconName = "star",
                    pointsRequired = 100,
                    category = "courses"
                ),
                Achievement(
                    id = "planner",
                    name = "Planificador",
                    description = "Crea tu primera tarea",
                    iconName = "medal",
                    pointsRequired = 50,
                    category = "tasks"
                ),
                Achievement(
                    id = "responsible",
                    name = "Responsable",
                    description = "Completa 5 tareas",
                    iconName = "trophy",
                    pointsRequired = 150,
                    category = "tasks"
                ),
                Achievement(
                    id = "dedicated",
                    name = "Dedicado",
                    description = "Mantén una racha de 7 días",
                    iconName = "star",
                    pointsRequired = 200,
                    category = "streaks"
                ),
                Achievement(
                    id = "master",
                    name = "Maestro",
                    description = "Alcanza el nivel 5",
                    iconName = "trophy",
                    pointsRequired = 500,
                    category = "level"
                ),
                Achievement(
                    id = "perfectionist",
                    name = "Perfeccionista",
                    description = "Completa 10 tareas a tiempo",
                    iconName = "medal",
                    pointsRequired = 300,
                    category = "tasks"
                ),
                Achievement(
                    id = "early_bird",
                    name = "Madrugador",
                    description = "Completa una tarea antes de tiempo",
                    iconName = "star",
                    pointsRequired = 100,
                    category = "tasks"
                )
            )
        }
    }
}
