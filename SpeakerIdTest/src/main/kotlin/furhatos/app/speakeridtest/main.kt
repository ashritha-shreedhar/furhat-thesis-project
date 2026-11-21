package furhatos.app.speakeridtest

import furhatos.app.speakeridtest.flow.Init
import furhatos.flow.kotlin.Flow
import furhatos.skills.Skill

class SpeakeridtestSkill : Skill() {
    override fun start() {
        Flow().run(Init)
    }
}

fun main(args: Array<String>) {
    Skill.main(args)
}
