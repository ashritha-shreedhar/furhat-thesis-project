package furhatos.app.speakeridtest.flow

import furhatos.flow.kotlin.*

val Init: State = state(Parent) {
    onEntry {
        // Attend a user who is already present.
        if (users.hasAny()) {
            furhat.attend(users.random)
            print(users.all
            )
        }

        furhat.say("Please speak. I will listen and tell you the user ID.")

        furhat.listen(
            timeout = 15000,
            endSil = 5000,
            maxSpeech = 60000
        )
    }

    // Log interim recognition while Furhat is listening.
    onInterimResponse(endSil = 500) {
        println("Interim speech: ${it.speech.text}")
    }

    onResponse {
        val recognizedText = it.text
        val speakerId = it.userId

        println("Completed speech: $recognizedText")
        println("Speaker user ID: $speakerId")

        // Temporary spoken confirmation so you can see the ID on the Dashboard.
        furhat.say("I heard: $recognizedText. Your Furhat user ID is $speakerId.")

        // Listen again after the confirmation finishes.
        furhat.listen(
            timeout = 15000,
            endSil = 5000,
            maxSpeech = 60000
        )
    }

    onNoResponse {
        println("No speech detected; listening again.")

        furhat.listen(
            timeout = 15000,
            endSil = 5000,
            maxSpeech = 60000
        )
    }
}